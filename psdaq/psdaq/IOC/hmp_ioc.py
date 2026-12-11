#!/usr/bin/env python3
"""
A simple caproto IOC that talks SCPI over a raw TCP socket (default port 5025).
It sends ``*IDN?`` and publishes the reply in a string PV, and sends
``OUTP:GEN?`` and publishes the 0/1 reply in a binary PV.

Example
-------
    python hmp_ioc.py --prefix MY:DEVICE: --host 192.168.0.10 --list-pvs

    caget -S MY:DEVICE:IDN
    caget MY:DEVICE:Output
    caget MY:DEVICE:Connected
    caput MY:DEVICE:Read 1        # force a re-query
"""
import asyncio
import logging
import datetime as dt

from caproto import ChannelType, LogFormatter, SkipWrite, AlarmStatus, AlarmSeverity
from caproto.server import PVGroup, SubGroup, pvproperty, run, template_arg_parser

logger = logging.getLogger('hmp_ioc')

class AdminIOC(PVGroup):
    dt_fmt = "%m/%d/%Y %H:%M:%S"
    td_fmt = "{days} days, {hours:02d}:{minutes:02d}:{seconds:02d}"
    heartbeat = pvproperty(
        value=0,
        name='HEARTBEAT',
        dtype=ChannelType.LONG,
        read_only=True,
        doc='IOC admin heartbeat'
    )
    tod = pvproperty(
        value='',
        name='TOD',
        dtype=ChannelType.STRING,
        read_only=True,
        doc='IOC admin time of day'
    )
    starttod = pvproperty(
        value='',
        name='STARTTOD',
        dtype=ChannelType.STRING,
        read_only=True,
        doc='IOC admin boot time of day'
    )
    uptime = pvproperty(
        value='',
        name='UPTIME',
        dtype=ChannelType.STRING,
        read_only=True,
        doc='IOC admin uptime'
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.boot = None
        self.count = 0

    @classmethod
    def parse_dt(cls, datetime):
        return datetime.strftime(cls.dt_fmt)

    @classmethod
    def parse_td(cls, timedelta):
        days = timedelta.days
        hours, remainder = divmod(timedelta.seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return cls.td_fmt.format(days=days, hours=hours, minutes=minutes, seconds=seconds)

    @heartbeat.startup
    async def heartbeat(self, instance, async_lib):
        # set the boot time
        self.boot = dt.datetime.now()
        await self.starttod.write(self.parse_dt(self.boot))
        await self.tod.write(self.parse_dt(self.boot))

        # set the boot uptime
        uptime_td = dt.timedelta()
        await self.uptime.write(self.parse_td(uptime_td))

        # initialize heartbeat
        await instance.write(self.count)

    @heartbeat.scan(period=1.0, stop_on_error=False, use_scan_field=False)
    async def heartbeat(self, instance, async_lib):
        # set the time of day
        now = dt.datetime.now()
        await self.tod.write(self.parse_dt(now))

        # set the uptime
        uptime_td = now - self.boot
        await self.uptime.write(self.parse_td(uptime_td))

        # increment heartbeat
        self.count += 1
        await instance.write(self.count)


class HMPIOC(PVGroup):
    """Publishes the ``*IDN?`` and ``OUTP:GEN?`` state of a SCPI device."""

    LONG_STR_LEN=128
    SHORT_STR_LEN=40
    # A DBR_STRING is capped at 40 characters, which is usually too short for
    # an *IDN? response, so serve it as a long string (char waveform) instead.
    # Read it with `caget -S` / `caproto-get -S`.
    idn = pvproperty(
        value='',
        name='IDN',
        dtype=ChannelType.CHAR,
        max_length=LONG_STR_LEN,
        read_only=True,
        alarm_group='device',
        doc='Device identification string (*IDN? response)',
    )
    version = pvproperty(
        value='',
        name='VERSION',
        dtype=ChannelType.STRING,
        read_only=True,
        alarm_group='device',
        doc='Device version string (SYST:VERS? reponse)',
    )
    mode = pvproperty(
        value='REMOTE',
        name='MODE',
        enum_strings=['LOCAL', 'REMOTE', 'RWLOCK', 'MIX'],
        dtype=ChannelType.ENUM,
        doc='Device operation mode (SYST:%{LOC|REM|RWL|MIX})',
    )
    send = pvproperty(
        value='',
        name='SEND',
        dtype=ChannelType.CHAR,
        max_length=LONG_STR_LEN,
        doc='Send raw command to device',
    )
    recv = pvproperty(
        value='',
        name='RECV',
        dtype=ChannelType.CHAR,
        max_length=LONG_STR_LEN,
        read_only=True,
        doc='Recv raw command from device',
    )
    output = pvproperty(
        value='OFF',
        name='OUTPUT',
        enum_strings=['OFF', 'ON'],
        dtype=ChannelType.ENUM,
        doc='General output state (OUTP:GEN? response, 0 or 1)',
    )
    output_rbv = pvproperty(
        value='OFF',
        name='OUTPUT_RBV',
        enum_strings=['OFF', 'ON'],
        dtype=ChannelType.ENUM,
        read_only=True,
        alarm_group='device',
        doc='General output state (OUTP:GEN? response, 0 or 1)',
    )
    connected = pvproperty(
        value='Disconnected',
        name='CONNECTED',
        enum_strings=['Disconnected', 'Connected'],
        dtype=ChannelType.ENUM,
        read_only=True,
        alarm_group='status',
        doc='State of the last query attempt',
    )
    error = pvproperty(
        value='',
        name='ERROR',
        dtype=ChannelType.CHAR,
        max_length=LONG_STR_LEN,
        read_only=True,
        doc='Last connection/query error, empty if none',
    )
    read = pvproperty(
        value=0,
        name='RECONNECT',
        dtype=int,
        doc='Write any value to re-query the device now',
    )

    def __init__(self, *args, host, port=5025, timeout=0.5, interval=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.host = host
        self.port = port
        self.timeout = timeout
        self.interval = interval
        self.devlock = None
        self.enabled = True
        self.update_queries = [
            '*IDN?\n',
            'SYST:VERS?\n',
            'OUTP:GEN?\n'
        ]
        self.update_dests = [
            (self.idn, self.parse_lstr, ()),
            (self.version, self.parse_str, ()),
            (self.output_rbv, self.parse_intenum, ('0', '1')),
        ]
        
        channel_info = self.channel_info()
        logger.debug('%s:%d -- device has %d output channels', self.host, self.port, len(channel_info))
        for num, (channel_queries, channel_dests) in enumerate(channel_info):
            self.update_queries += [
                f'INST OUTP{num+1}\n',
            ]
            self.update_queries += channel_queries
            self.update_dests += [
                (None, None, ()),
            ]
            self.update_dests += channel_dests

    @classmethod
    def parse_lstr(cls, value):
        return value[:cls.LONG_STR_LEN]

    @classmethod
    def parse_str(cls, value):
        return value[:cls.SHORT_STR_LEN]

    @classmethod
    def parse_flt(cls, value):
        return float(value)

    @classmethod
    def parse_intenum(cls, value, *choices):
        if value in choices:
            return int(value)
        else:
            raise ValueError(f'Unexpected enum value: {value}')

    def channel_info(self):
        return []

    async def __ainit__(self, async_lib):
        """Query at startup, then keep re-querying so the IOC self-heals."""
        self.devlock = async_lib.library.Lock()
        while True:
            try:
                await self.update()
            except Exception as ex:
                msg = f'{type(ex).__name__}: {ex}'
                logger.error('Update call of %s:%d failed -- %s',
                             self.host, self.port, msg)
            if self.interval <= 0:
                return
            await async_lib.library.sleep(self.interval)

    async def query(self, *commands):
        """Send each command over one connection, returning one line each."""
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(self.host, self.port), self.timeout
        )
        try:
            replies = []
            for command in commands:
                writer.write(command.encode('ascii'))
                await writer.drain()
                if '?' in command:
                    reply = await asyncio.wait_for(reader.readline(), self.timeout)
                    replies.append(reply.decode('ascii', errors='replace').strip())
                else:
                    replies.append('')
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass
        return replies

    async def push(self, command, param=None, force=False, channel=None):
        async with self.devlock:
            if not self.enabled and not force:
                logger.debug('%s:%d -- push disabled in local mode', self.host, self.port)
                raise SkipWrite

            if channel is not None:
                prefix = f'INST OUTP{channel}\n'
            else:
                prefix = ''

            if param is not None:
                cmd = f'{prefix}{command} {param}\n'
            else:
                cmd = f'{prefix}{command}\n'

            try:
                return await self.query(cmd)
            except Exception as ex:
                msg = f'{type(ex).__name__}: {ex}'
                logger.error('Query of %s:%d failed -- %s',
                               self.host, self.port, msg)
                await self.error.write(self.parse_lstr(msg))
                raise SkipWrite

    async def update_calc(self):
        pass

    async def set_channel_alarm(self, name, status, severity, publish=True):
        pass

    async def set_alarm(self, name, status, severity, publish=True):
        if name in self.alarms:
            await self.alarms[name].write(status=status,
                                          severity=severity,
                                          publish=publish)
        await self.set_channel_alarm(name, status, severity, publish)

    async def update(self):
        """Query the device and push the results into the PVs."""
        async with self.devlock:
            if not self.enabled:
                logger.debug('%s:%d -- query disabled in local mode')
                return False

            try:
                reply = await self.query(*self.update_queries)
            except Exception as ex:
                msg = f'{type(ex).__name__}: {ex}'
                logger.error('Query of %s:%d failed -- %s',
                             self.host, self.port, msg)
                await self.connected.write('Disconnected',
                                           status=AlarmStatus.STATE,
                                           severity=AlarmSeverity.MAJOR_ALARM)
                await self.error.write(self.parse_lstr(msg))
                # Set the device comm alarm if not already done
                if (self.alarms['device'].status != AlarmStatus.COMM or
                    self.alarms['device'].severity != AlarmSeverity.INVALID_ALARM):
                    await self.set_alarm('device',
                                         status=AlarmStatus.COMM,
                                         severity=AlarmSeverity.INVALID_ALARM)
                return False

        status = True
        # If the query didn't throw an exception then we are connected 
        await self.connected.write('Connected',
                                   status=AlarmStatus.NO_ALARM,
                                   severity=AlarmSeverity.NO_ALARM)
        # Clear alarm values but don't publish since all the pvs will also be updated
        await self.set_alarm('device',
                             status=AlarmStatus.NO_ALARM,
                             severity=AlarmSeverity.NO_ALARM,
                             publish=False)

        for value, query, (dest, parse, args) in zip(reply, self.update_queries, self.update_dests):
            # Strip trailing newlines + '?' from the query string for printing
            query = query.rstrip('?\n')
            if dest is None:
                logger.debug('%s:%d -> %s', self.host, self.port, query)
                continue
            else:
                logger.debug('%s:%d -> %s=%s', self.host, self.port, query, value)
            try:
                await dest.write(parse(value, *args) if parse is not None else value)
            except ValueError as ex:
                msg = f'Unexpected {query} response: {ex}'
                logger.warning('%s:%d -- %s', self.host, self.port, msg)
                await self.error.write(self.parse_lstr(msg))
                status = False

        await self.update_calc()

        # If no errors were thrown on the update then clear the errors
        if status:
            await self.error.write('')

        return status
            
    @read.putter
    async def read(self, instance, value):
        await self.mode.write('REMOTE')
        await self.update()
        return value

    @send.putter
    async def send(self, instance, value):
        try:
            reply = await self.push(value)
            msg = reply[0]
            logger.debug('%s:%d -> %s=%s', self.host, self.port, value, msg)
            # write the reponse in the recv pv
            await self.recv.write(self.parse_lstr(msg),
                                  status=AlarmStatus.NO_ALARM,
                                  severity=AlarmSeverity.NO_ALARM)
        except SkipWrite:
            logger.error('%s:%d -> %s failed', self.host, self.port, value)
            await self.recv.write('Bad Command',
                                  status=AlarmStatus.COMM,
                                  severity=AlarmSeverity.MAJOR_ALARM)
        return value


    @mode.putter
    async def mode(self, instance, value):
        backup = self.enabled
        self.enabled = (value != 'LOCAL')
        cmd = 'SYST:' + value[:3]
        try:
            await self.push(cmd, force=True)
            logger.info('%s:%d -> %s, enabled=%s', self.host, self.port, cmd, self.enabled)
            return value
        except SkipWrite:
            self.enabled = backup
            logger.error('%s:%d -> %s failed, enabled=%s', self.host, self.port, cmd, self.enabled)
            raise

    @output.putter
    async def output(self, instance, value):
        try:
            await self.push('OUTP:GEN', param=value)
            logger.debug('%s:%d -> OUTP:GEN %s', self.host, self.port, value)
            await self.update()
            return value
        except SkipWrite:
            logger.error('%s:%d -> OUTP:GEN %s failed', self.host, self.port, value)
            raise


class HMPCHAN(PVGroup):

    select = pvproperty(
        value='OFF',
        name='SELECT',
        enum_strings=['OFF', 'ON'],
        dtype=ChannelType.ENUM,
        doc='Set channel output select (OUTP:SEL)',
    )
    select_rbv = pvproperty(
        value='OFF',
        name='SELECT_RBV',
        enum_strings=['OFF', 'ON'],
        dtype=ChannelType.ENUM,
        read_only=True,
        alarm_group='device',
        doc='Channel output select (OUTP:SEL? response, 0 or 1)',
    )
    output = pvproperty(
        value='OFF',
        name='OUTPUT',
        enum_strings=['OFF', 'ON'],
        dtype=ChannelType.ENUM,
        doc='Set channel output state (OUTP:STAT)',
    )
    output_rbv = pvproperty(
        value='OFF',
        name='OUTPUT_RBV',
        enum_strings=['OFF', 'ON'],
        dtype=ChannelType.ENUM,
        read_only=True,
        alarm_group='device',
        doc='Channel output state (OUTP:STAT? response, 0 or 1)',
    )
    status = pvproperty(
        value='OFF',
        name='STATUS',
        enum_strings=['OFF', 'SEL', 'INVALID', 'ON'],
        dtype=ChannelType.ENUM,
        read_only=True,
        alarm_group='device',
        doc='Channel output status (calculated value)',
    )
    volt = pvproperty(
        value=0.0,
        name='VOLT',
        record='ai',
        precision=3,
        units='V',
        dtype=ChannelType.DOUBLE,
        read_only=True,
        alarm_group='device',
        doc='Measured voltage of chan (MEAS:VOLT? response)',
    )
    set_volt = pvproperty(
        value=0.0,
        name='SET_VOLT',
        record='ao',
        precision=3,
        units='V',
        dtype=ChannelType.DOUBLE,
        doc='Modify setpoint voltage of chan (VOLT)', 
    )
    set_volt_rbv = pvproperty(
        value=0.0,
        name='SET_VOLT_RBV',
        record='ai',
        precision=3,
        units='V',
        dtype=ChannelType.DOUBLE,
        read_only=True,
        alarm_group='device',
        doc='Setpoint voltage of chan (VOLT? response)',
    )
    volt_min = pvproperty(
        value=0.0,
        name='VOLT_MIN',
        record='ai',
        precision=3,
        units='V',
        dtype=ChannelType.DOUBLE,
        read_only=True,
        alarm_group='device',
        doc='Minimum voltage of chan (VOLT? MIN response)',
    )
    volt_max = pvproperty(
        value=0.0,
        name='VOLT_MAX',
        record='ai',
        precision=3,
        units='V',
        dtype=ChannelType.DOUBLE,
        read_only=True,
        alarm_group='device',
        doc='Maximum voltage of chan (VOLT? MAX response)',
    )
    volt_twk = pvproperty(
        value='DOWN',
        name='VOLT_TWK',
        enum_strings=['DOWN', 'UP'],
        dtype=ChannelType.ENUM,
        doc='Voltage tweak of chan (CURR DOWN|UP)',
    )
    volt_step_rbv = pvproperty(
        value=0.0,
        name='VOLT_STEP_RBV',
        record='ai',
        precision=3,
        units='V',
        dtype=ChannelType.DOUBLE,
        read_only=True,
        alarm_group='device',
        doc='Step voltage of chan (VOLT:STEP? response)',
    )
    volt_step = pvproperty(
        value=0.0,
        name='VOLT_STEP',
        record='ao',
        precision=3,
        units='V',
        dtype=ChannelType.DOUBLE,
        doc='Modify step voltage of chan (VOLT:STEP)',
    )
    curr = pvproperty(
        value=0.0,
        name='CURR',
        record='ai',
        precision=4,
        units='A',
        dtype=ChannelType.DOUBLE,
        read_only=True,
        alarm_group='device',
        doc='Measured curr of chan (MEAS:CURR? response)',
    )
    set_curr = pvproperty(
        value=0.0,
        name='SET_CURR',
        record='ao',
        precision=3,
        units='A',
        dtype=ChannelType.DOUBLE,
        doc='Modify setpoint current of chan (CURR)',
    )
    set_curr_rbv = pvproperty(
        value=0.0,
        name='SET_CURR_RBV',
        record='ai',
        precision=3,
        units='A',
        dtype=ChannelType.DOUBLE,
        read_only=True,
        alarm_group='device',
        doc='Setpoint current of chan (CURR? response)',
    )
    curr_min = pvproperty(
        value=0.0,
        name='CURR_MIN',
        record='ai',
        precision=3,
        units='A',
        dtype=ChannelType.DOUBLE,
        read_only=True,
        alarm_group='device',
        doc='Minimum current of chan (CURR? MIN response)',
    )
    curr_max = pvproperty(
        value=0.0,
        name='CURR_MAX',
        record='ai',
        precision=3,
        units='A',
        dtype=ChannelType.DOUBLE,
        read_only=True,
        alarm_group='device',
        doc='Maximum current of chan (CURR? MAX response)',
    )
    curr_twk = pvproperty(
        value='DOWN',
        name='CURR_TWK',
        enum_strings=['DOWN', 'UP'],
        dtype=ChannelType.ENUM,
        doc='Current tweak of chan (CURR DOWN|UP)',
    )
    curr_step = pvproperty(
        value=0.0,
        name='CURR_STEP',
        record='ao',
        precision=3,
        units='A',
        dtype=ChannelType.DOUBLE,
        doc='Modify step current of chan (CURR:STEP)',
    )
    curr_step_rbv = pvproperty(
        value=0.0,
        name='CURR_STEP_RBV',
        record='ai',
        precision=3,
        units='A',
        dtype=ChannelType.DOUBLE,
        read_only=True,
        alarm_group='device',
        doc='Step current of chan (CURR:STEP? response)',
    )

    def __init__(self, *args, channel=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.parent = None
        self.channel = channel
        self.update_queries = [
            'OUTP:SEL?\n',
            'OUTP:STAT?\n',
            'MEAS:VOLT?\n',
            'VOLT?\n',
            'VOLT? MIN\n',
            'VOLT? MAX\n',
            'VOLT:STEP?\n',
            'MEAS:CURR?\n',
            'CURR?\n',
            'CURR? MIN\n',
            'CURR? MAX\n',
            'CURR:STEP?\n',
        ]
        self.update_dests = [
            (self.select_rbv, HMPIOC.parse_intenum, ('0', '1')),
            (self.output_rbv, HMPIOC.parse_intenum, ('0', '1')),
            (self.volt, HMPIOC.parse_flt, ()),
            (self.set_volt_rbv, HMPIOC.parse_flt, ()),
            (self.volt_min, HMPIOC.parse_flt, ()),
            (self.volt_max, HMPIOC.parse_flt, ()),
            (self.volt_step_rbv, HMPIOC.parse_flt, ()),
            (self.curr, HMPIOC.parse_flt, ()),
            (self.set_curr_rbv, HMPIOC.parse_flt, ()),
            (self.curr_min, HMPIOC.parse_flt, ()),
            (self.curr_max, HMPIOC.parse_flt, ()),
            (self.curr_step_rbv, HMPIOC.parse_flt, ()),
        ]

    async def update_calc(self):
        status = 'INVALID'
        if self.select_rbv.value == 'OFF':
            status = 'OFF'
        elif self.select_rbv.value == 'ON':
            if self.output_rbv.value =='ON':
                status = 'ON'
            elif self.output_rbv.value =='OFF':
                status = 'SEL'
        await self.status.write(status)

    async def set_alarm(self, name, status, severity, publish=True):
        if name in self.alarms:
            await self.alarms[name].write(status=status,
                                          severity=severity,
                                          publish=publish)

    @select.putter
    async def select(self, instance, value):
        if self.parent is not None:
            await self.parent.push('OUTP:SEL', param=value, channel=self.channel)
            logger.debug('%s:%d (chan %d) -> OUTP:SEL %s',
                         self.parent.host, self.parent.port, self.channel, value)
            await self.parent.update()
        return value

    @output.putter
    async def output(self, instance, value):
        if self.parent is not None:
            await self.parent.push('OUTP:STAT', param=value, channel=self.channel)
            logger.debug('%s:%d (chan %d) -> OUTP:STAT %s',
                         self.parent.host, self.parent.port, self.channel, value)
            await self.parent.update()
        return value

    @set_volt.putter
    async def set_volt(self, instance, value):
        if self.parent is not None:
            voltage = f'{value:.3f}'
            await self.parent.push('VOLT', param=voltage, channel=self.channel)
            logger.debug('%s:%d (chan %d) -> VOLT %s',
                         self.parent.host, self.parent.port, self.channel, voltage)
            await self.parent.update()
        return value

    @volt_twk.putter
    async def volt_twk(self, instance, value):
        if self.parent is not None:
            await self.parent.push('VOLT', param=value, channel=self.channel)
            logger.debug('%s:%d (chan %d) -> VOLT %s',
                         self.parent.host, self.parent.port, self.channel, value)
            await self.parent.update()
        return value

    @volt_step.putter
    async def volt_step(self, instance, value):
        if self.parent is not None:
            voltage = f'{value:.3f}'
            await self.parent.push('VOLT:STEP', param=voltage, channel=self.channel)
            logger.debug('%s:%d (chan %d) -> VOLT:STEP %s',
                         self.parent.host, self.parent.port, self.channel, voltage)
            await self.parent.update()
        return value

    @set_curr.putter
    async def set_curr(self, instance, value):
        if self.parent is not None:
            current = f'{value:.3f}'
            await self.parent.push('CURR', param=current, channel=self.channel)
            logger.debug('%s:%d (chan %d) -> CURR %s',
                         self.parent.host, self.parent.port, self.channel, current)
            await self.parent.update()
        return value

    @curr_twk.putter
    async def curr_twk(self, instance, value):
        if self.parent is not None:
            await self.parent.push('CURR', param=value, channel=self.channel)
            logger.debug('%s:%d (chan %d) -> CURR %s',
                         self.parent.host, self.parent.port, self.channel, value)
            await self.parent.update()
        return value

    @curr_step.putter
    async def curr_step(self, instance, value):
        if self.parent is not None:
            current = f'{value:.3f}'
            await self.parent.push('CURR:STEP', param=current, channel=self.channel)
            logger.debug('%s:%d (chan %d) -> CURR:STEP %s',
                         self.parent.host, self.parent.port, self.channel, current)
            await self.parent.update()
        return value


class HMPN1IOC(HMPIOC):
    chan1 = SubGroup(HMPCHAN, prefix="1:", channel=1)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.chan1.parent = self

    def channel_info(self):
        return [
            (self.chan1.update_queries, self.chan1.update_dests),
        ]

    async def update_calc(self):
        await self.chan1.update_calc()

    async def set_channel_alarm(self, name, status, severity, publish=True):
        await self.chan1.set_alarm(name, status, severity, publish)


class HMPN2IOC(HMPIOC):
    chan1 = SubGroup(HMPCHAN, prefix="1:", channel=1)
    chan2 = SubGroup(HMPCHAN, prefix="2:", channel=2)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.chan1.parent = self
        self.chan2.parent = self

    def channel_info(self):
        return [
            (self.chan1.update_queries, self.chan1.update_dests),
            (self.chan2.update_queries, self.chan2.update_dests),
        ]

    async def update_calc(self):
        await self.chan1.update_calc()
        await self.chan2.update_calc()

    async def set_channel_alarm(self, name, status, severity, publish=True):
        await self.chan1.set_alarm(name, status, severity, publish)
        await self.chan2.set_alarm(name, status, severity, publish)


class HMPN3IOC(HMPIOC):
    chan1 = SubGroup(HMPCHAN, prefix="1:", channel=1)
    chan2 = SubGroup(HMPCHAN, prefix="2:", channel=2)
    chan3 = SubGroup(HMPCHAN, prefix="3:", channel=3)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.chan1.parent = self
        self.chan2.parent = self
        self.chan3.parent = self

    def channel_info(self):
        return [
            (self.chan1.update_queries, self.chan1.update_dests),
            (self.chan2.update_queries, self.chan2.update_dests),
            (self.chan3.update_queries, self.chan3.update_dests),
        ]

    async def update_calc(self):
        await self.chan1.update_calc()
        await self.chan2.update_calc()
        await self.chan3.update_calc()

    async def set_channel_alarm(self, name, status, severity, publish=True):
        await self.chan1.set_alarm(name, status, severity, publish)
        await self.chan2.set_alarm(name, status, severity, publish)
        await self.chan3.set_alarm(name, status, severity, publish)

        
class HMPN4IOC(HMPIOC):
    chan1 = SubGroup(HMPCHAN, prefix="1:", channel=1)
    chan2 = SubGroup(HMPCHAN, prefix="2:", channel=2)
    chan3 = SubGroup(HMPCHAN, prefix="3:", channel=3)
    chan4 = SubGroup(HMPCHAN, prefix="4:", channel=4)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.chan1.parent = self
        self.chan2.parent = self
        self.chan3.parent = self
        self.chan4.parent = self

    def channel_info(self):
        return [
            (self.chan1.update_queries, self.chan1.update_dests),
            (self.chan2.update_queries, self.chan2.update_dests),
            (self.chan3.update_queries, self.chan3.update_dests),
            (self.chan4.update_queries, self.chan4.update_dests),
        ]

    async def update_calc(self):
        await self.chan1.update_calc()
        await self.chan2.update_calc()
        await self.chan3.update_calc()
        await self.chan4.update_calc()

    async def set_channel_alarm(self, name, status, severity, publish=True):
        await self.chan1.set_alarm(name, status, severity, publish)
        await self.chan2.set_alarm(name, status, severity, publish)
        await self.chan3.set_alarm(name, status, severity, publish)
        await self.chan4.set_alarm(name, status, severity, publish)


def main():
    parser, split_args = template_arg_parser(
        desc=__doc__,
        default_prefix='MY:DEVICE:',
        supported_async_libs=('asyncio',),
    )
    parser.add_argument('--host', type=str, required=True,
                        help='Hostname or IP address of the device')
    parser.add_argument('--port', type=int, default=5025,
                        help='TCP port of the device (default: 5025)')
    parser.add_argument('--nchannels', type=int, default=3, choices=range(1, 5), metavar="[1-4]",
                        help='Number of output channels of the device (default: 3)')
    parser.add_argument('--timeout', type=float, default=0.5,
                        help='Connect/read timeout in seconds (default: 0.5)')
    parser.add_argument('--interval', type=float, default=1.0,
                        help='Re-query period in seconds, <=0 to query only '
                             'at startup and on demand (default: 1.0)')
    args = parser.parse_args()
    ioc_options, run_options = split_args(args)

    ioccls = {
        1: HMPN1IOC,
        2: HMPN2IOC,
        3: HMPN3IOC,
        4: HMPN4IOC,
    }

    # caproto installs its own handler on the 'caproto' logger; give ours one
    # too so the device chatter shows up without duplicating caproto's lines.
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(LogFormatter(fmt="%(color)s[%(levelname)1.1s %(asctime)s.%(msecs)03d "
                                              "%(module)12s:%(lineno)5d]%(end_color)s %(message)s",
                                          datefmt='%H:%M:%S'))
        logger.addHandler(handler)
        if args.quiet:
            logger.setLevel(logging.WARNING)
        elif args.verbose:
            logger.setLevel(logging.DEBUG)
        else:
            logger.setLevel(logging.INFO)

    # Make the IOC prefix based on the main prefix
    admin_ioc_options = ioc_options | {'prefix': 'IOC:'+ioc_options['prefix']}
    # Create the pvgroups
    admin_ioc = AdminIOC(**admin_ioc_options)
    ioc = ioccls[args.nchannels](host=args.host, port=args.port, timeout=args.timeout,
                                 interval=args.interval, **ioc_options)
    pvdb = {}
    pvdb.update(admin_ioc.pvdb)
    pvdb.update(ioc.pvdb)
    run(pvdb, **run_options, startup_hook=ioc.__ainit__)


if __name__ == '__main__':
    main()
