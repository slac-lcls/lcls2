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
        # The scan hook runs as its own task, so the boot time has to be set
        # here rather than in a startup hook that would race against it.
        self.boot = dt.datetime.now()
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

    @heartbeat.scan(period=1.0, stop_on_error=False, use_scan_field=False)
    async def heartbeat(self, instance, async_lib):
        # set the boot time of day, which only has to be published once
        if self.count == 0:
            await self.starttod.write(self.parse_dt(self.boot))

        # set the time of day
        now = dt.datetime.now()
        await self.tod.write(self.parse_dt(now))

        # set the uptime
        uptime_td = now - self.boot
        await self.uptime.write(self.parse_td(uptime_td))

        # increment heartbeat
        self.count += 1
        await instance.write(self.count)


class AlarmGroup(PVGroup):
    """A PVGroup whose alarm groups are only rewritten when they change."""

    async def set_alarm(self, name, status, severity, publish=True):
        # Use get() so a missing group isn't created by the defaultdict
        alarm = self.alarms.get(name)
        if alarm is None:
            return
        if alarm.status == status and alarm.severity == severity:
            return
        await alarm.write(status=status, severity=severity, publish=publish)


class HMPIOC(AlarmGroup):
    """Publishes the ``*IDN?`` and ``OUTP:GEN?`` state of a SCPI device."""

    LONG_STR_LEN = 128
    SHORT_STR_LEN = 39
    # A batch of commands ends with *OPC?, whose reply proves the replies to
    # everything before it arrived in step with the commands that asked for them
    OPC_QUERY = '*OPC?\n'
    OPC_REPLY = '1'
    # Set by hmp_ioc_class() to the channel subgroup attributes of the device
    channel_names = ()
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
        doc='Device version string (SYST:VERS? response)',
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
        doc='Recv raw response from device',
    )
    output = pvproperty(
        value='OFF',
        name='OUTPUT',
        enum_strings=['OFF', 'ON'],
        dtype=ChannelType.ENUM,
        doc='Set general output state (OUTP:GEN)',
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
    reconnect = pvproperty(
        value=0,
        name='RECONNECT',
        dtype=int,
        doc='Write any value to re-query the device now',
    )

    def __init__(self, *args, host, port=5025, timeout=0.5, batch_timeout=5.0,
                 interval=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.host = host
        self.port = port
        self.timeout = timeout
        self.batch_timeout = batch_timeout
        self.interval = interval
        # The server starts listening before the startup hook runs, so the lock
        # has to exist before any client can reach a putter.
        self.devlock = asyncio.Lock()
        self.enabled = True
        self.reader = None
        self.writer = None
        self.initialized = False
        # Values that cannot change while the device is connected, so they only
        # need to be read once per connection rather than every cycle.
        self.static_queries = [
            '*IDN?\n',
            'SYST:VERS?\n',
        ]
        self.static_dests = [
            (self.idn, self.parse_lstr, ()),
            (self.version, self.parse_str, ()),
        ]
        self.update_queries = [
            'OUTP:GEN?\n',
        ]
        self.update_dests = [
            (self.output_rbv, self.parse_intenum, ('0', '1')),
        ]

        # The subgroups already exist by now, since PVGroup.__init__ creates
        # them before we get here.
        self.channels = [getattr(self, name) for name in self.channel_names]
        logger.debug('%s:%d -- device has %d output channels',
                     self.host, self.port, len(self.channels))
        for chan in self.channels:
            # Every channel query has to be preceded by selecting the channel
            select = [f'INST OUTP{chan.channel}\n']
            self.static_queries += select + chan.static_queries
            self.static_dests += [(None, None, ())] + chan.static_dests
            self.update_queries += select + chan.update_queries
            self.update_dests += [(None, None, ())] + chan.update_dests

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
    def parse_exc(cls, ex):
        """Describe an exception, some of which (eg TimeoutError) are blank."""
        return f'{type(ex).__name__}: {ex}' if str(ex) else type(ex).__name__

    @classmethod
    def parse_intenum(cls, value, *choices):
        if value in choices:
            return int(value)
        else:
            raise ValueError(f'Unexpected enum value: {value}')

    async def __ainit__(self, async_lib):
        """Query at startup, then keep re-querying so the IOC self-heals."""
        while True:
            try:
                await self.update()
            except Exception as ex:
                msg = self.parse_exc(ex)
                logger.error('Update call of %s:%d failed -- %s',
                             self.host, self.port, msg)
            if self.interval <= 0:
                return
            await async_lib.library.sleep(self.interval)

    def reset(self):
        """Drop the device connection, without blocking, so it is reopened."""
        if self.writer is not None:
            self.writer.close()
        self.reader = None
        self.writer = None
        self.initialized = False

    async def connect(self):
        """Open the device connection if needed, True if it had to be opened."""
        if self.writer is not None and not self.writer.is_closing():
            return False
        self.reset()
        self.reader, self.writer = await asyncio.wait_for(
            asyncio.open_connection(self.host, self.port), self.timeout
        )
        logger.info('%s:%d -- connection opened', self.host, self.port)
        return True

    async def query(self, *commands):
        """Send each command to the device, returning one line per query."""
        try:
            replies = []
            for command in commands:
                self.writer.write(command.encode('ascii'))
                await self.writer.drain()
                if '?' in command:
                    reply = await asyncio.wait_for(self.reader.readline(), self.timeout)
                    if not reply:
                        raise ConnectionError('device closed the connection')
                    replies.append(reply.decode('ascii', errors='replace').strip())
                else:
                    replies.append('')
            return replies
        except BaseException:
            # Any failure part way through leaves the replies out of step with
            # the commands, so the connection has to be thrown away.  This also
            # covers the CancelledError from a batch_timeout expiring.
            self.reset()
            raise

    async def query_batch(self, *commands):
        """Query the device, checking the replies came back in step.

        The batch timeout bounds the whole exchange, since the per-command
        timeout alone would let a sick device hold the lock for ages.
        """
        replies = await asyncio.wait_for(
            self.query(*commands, self.OPC_QUERY), self.batch_timeout
        )
        if replies[-1] != self.OPC_REPLY:
            # The device said something we never asked for, so every reply
            # after it belongs to the wrong command.  Nothing in this batch can
            # be trusted, and the connection has to be resynchronized.
            self.reset()
            raise ConnectionError(f'Reply out of step with commands, '
                                  f'{self.OPC_QUERY.strip()} gave {replies[-1]!r}')
        return replies[:-1]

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
                await self.connect()
                return await self.query_batch(cmd)
            except Exception as ex:
                msg = self.parse_exc(ex)
                logger.error('Query of %s:%d failed -- %s',
                               self.host, self.port, msg)
                await self.error.write(self.parse_lstr(msg))
                raise SkipWrite

    async def update_calc(self):
        for chan in self.channels:
            await chan.update_calc()

    async def set_alarm(self, name, status, severity, publish=True):
        # Each channel keeps its own alarm groups, so they need setting too
        await super().set_alarm(name, status, severity, publish)
        for chan in self.channels:
            await chan.set_alarm(name, status, severity, publish)

    async def write_replies(self, replies, queries, dests):
        """Push a batch of replies into their PVs, False on a parse failure."""
        status = True
        for value, query, (dest, parse, args) in zip(replies, queries, dests):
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
        return status

    async def update(self):
        """Query the device and push the results into the PVs."""
        static = None
        async with self.devlock:
            if not self.enabled:
                logger.debug('%s:%d -- query disabled in local mode', self.host, self.port)
                return False

            try:
                await self.connect()
                # A fresh connection has to re-read the unchanging values
                if not self.initialized:
                    static = await self.query_batch(*self.static_queries)
                    self.initialized = True
                reply = await self.query_batch(*self.update_queries)
            except Exception as ex:
                msg = self.parse_exc(ex)
                logger.error('Query of %s:%d failed -- %s',
                             self.host, self.port, msg)
                await self.connected.write('Disconnected',
                                           status=AlarmStatus.STATE,
                                           severity=AlarmSeverity.MAJOR_ALARM)
                await self.error.write(self.parse_lstr(msg))
                # set_alarm is a no-op per group once the comm alarm is set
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

        if static is not None:
            if not await self.write_replies(static, self.static_queries,
                                            self.static_dests):
                status = False
        if not await self.write_replies(reply, self.update_queries,
                                        self.update_dests):
            status = False

        await self.update_calc()

        # If no errors were thrown on the update then clear the errors
        if status:
            await self.error.write('')

        return status

    @reconnect.putter
    async def reconnect(self, instance, value):
        await self.mode.write('REMOTE')
        await self.update()
        return value

    @send.putter
    async def send(self, instance, value):
        try:
            reply = await self.push(value)
            msg = reply[0]
            logger.debug('%s:%d -> %s=%s', self.host, self.port, value, msg)
            # write the response in the recv pv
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


class HMPCHAN(AlarmGroup):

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
        doc='Voltage tweak of chan (VOLT DOWN|UP)',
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
        # PVGroup.__init__ sets self.parent to the HMPIOC that owns us
        super().__init__(*args, **kwargs)
        self.channel = channel
        # The channel limits are fixed, so they are only read on connection
        self.static_queries = [
            'VOLT? MIN\n',
            'VOLT? MAX\n',
            'CURR? MIN\n',
            'CURR? MAX\n',
        ]
        self.static_dests = [
            (self.volt_min, HMPIOC.parse_flt, ()),
            (self.volt_max, HMPIOC.parse_flt, ()),
            (self.curr_min, HMPIOC.parse_flt, ()),
            (self.curr_max, HMPIOC.parse_flt, ()),
        ]
        self.update_queries = [
            'OUTP:SEL?\n',
            'OUTP:STAT?\n',
            'MEAS:VOLT?\n',
            'VOLT?\n',
            'VOLT:STEP?\n',
            'MEAS:CURR?\n',
            'CURR?\n',
            'CURR:STEP?\n',
        ]
        self.update_dests = [
            (self.select_rbv, HMPIOC.parse_intenum, ('0', '1')),
            (self.output_rbv, HMPIOC.parse_intenum, ('0', '1')),
            (self.volt, HMPIOC.parse_flt, ()),
            (self.set_volt_rbv, HMPIOC.parse_flt, ()),
            (self.volt_step_rbv, HMPIOC.parse_flt, ()),
            (self.curr, HMPIOC.parse_flt, ()),
            (self.set_curr_rbv, HMPIOC.parse_flt, ()),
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

    @select.putter
    async def select(self, instance, value):
        await self.parent.push('OUTP:SEL', param=value, channel=self.channel)
        logger.debug('%s:%d (chan %d) -> OUTP:SEL %s',
                     self.parent.host, self.parent.port, self.channel, value)
        await self.parent.update()
        return value

    @output.putter
    async def output(self, instance, value):
        await self.parent.push('OUTP:STAT', param=value, channel=self.channel)
        logger.debug('%s:%d (chan %d) -> OUTP:STAT %s',
                     self.parent.host, self.parent.port, self.channel, value)
        await self.parent.update()
        return value

    @set_volt.putter
    async def set_volt(self, instance, value):
        voltage = f'{value:.3f}'
        await self.parent.push('VOLT', param=voltage, channel=self.channel)
        logger.debug('%s:%d (chan %d) -> VOLT %s',
                     self.parent.host, self.parent.port, self.channel, voltage)
        await self.parent.update()
        return value

    @volt_twk.putter
    async def volt_twk(self, instance, value):
        await self.parent.push('VOLT', param=value, channel=self.channel)
        logger.debug('%s:%d (chan %d) -> VOLT %s',
                     self.parent.host, self.parent.port, self.channel, value)
        await self.parent.update()
        return value

    @volt_step.putter
    async def volt_step(self, instance, value):
        voltage = f'{value:.3f}'
        await self.parent.push('VOLT:STEP', param=voltage, channel=self.channel)
        logger.debug('%s:%d (chan %d) -> VOLT:STEP %s',
                     self.parent.host, self.parent.port, self.channel, voltage)
        await self.parent.update()
        return value

    @set_curr.putter
    async def set_curr(self, instance, value):
        current = f'{value:.3f}'
        await self.parent.push('CURR', param=current, channel=self.channel)
        logger.debug('%s:%d (chan %d) -> CURR %s',
                     self.parent.host, self.parent.port, self.channel, current)
        await self.parent.update()
        return value

    @curr_twk.putter
    async def curr_twk(self, instance, value):
        await self.parent.push('CURR', param=value, channel=self.channel)
        logger.debug('%s:%d (chan %d) -> CURR %s',
                     self.parent.host, self.parent.port, self.channel, value)
        await self.parent.update()
        return value

    @curr_step.putter
    async def curr_step(self, instance, value):
        current = f'{value:.3f}'
        await self.parent.push('CURR:STEP', param=current, channel=self.channel)
        logger.debug('%s:%d (chan %d) -> CURR:STEP %s',
                     self.parent.host, self.parent.port, self.channel, current)
        await self.parent.update()
        return value


def hmp_ioc_class(nchannels):
    """Build an HMPIOC subclass for a device with ``nchannels`` outputs."""
    attrs = {f'chan{num}': SubGroup(HMPCHAN, prefix=f'{num}:', channel=num)
             for num in range(1, nchannels + 1)}
    attrs['channel_names'] = tuple(attrs)
    return type(f'HMPN{nchannels}IOC', (HMPIOC,), attrs)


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
    parser.add_argument('--batch-timeout', type=float, default=5.0,
                        help='Timeout in seconds for a complete query cycle, '
                             'which bounds how long a sick device can block '
                             'writes to the device (default: 5.0)')
    parser.add_argument('--interval', type=float, default=1.0,
                        help='Re-query period in seconds, <=0 to query only '
                             'at startup and on demand (default: 1.0)')
    args = parser.parse_args()
    ioc_options, run_options = split_args(args)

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
    ioccls = hmp_ioc_class(args.nchannels)
    ioc = ioccls(host=args.host, port=args.port, timeout=args.timeout,
                 batch_timeout=args.batch_timeout,
                 interval=args.interval, **ioc_options)
    pvdb = {}
    pvdb.update(admin_ioc.pvdb)
    pvdb.update(ioc.pvdb)
    run(pvdb, **run_options, startup_hook=ioc.__ainit__)


if __name__ == '__main__':
    main()
