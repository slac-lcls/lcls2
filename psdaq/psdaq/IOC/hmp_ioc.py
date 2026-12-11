#!/usr/bin/env python3
"""
A caproto IOC for a Rohde & Schwarz HMP series bench power supply, talking SCPI
over a raw TCP socket (default port 5025).

It holds one connection open and polls the device every ``--interval`` seconds,
publishing the device state and each output channel's measured and setpoint
voltage and current.  Values that cannot change, such as ``*IDN?`` and the
channel limits, are only read when the connection is opened.  Every batch of
commands ends with ``*OPC?`` so that a reply arriving out of step with the
commands is detected and discarded rather than written to the wrong PV.

Writes are rejected while ``MODE`` is ``LOCAL``, and each write is read back
before it returns.  If the device stops answering, the PVs go to an INVALID
COMM alarm and the IOC keeps retrying until it reconnects.

PVs
---
``<prefix>`` carries the device itself, ``<prefix><n>:`` each output channel
(``n`` from 1 to ``--nchannels``), and ``IOC:<prefix>`` the IOC admin PVs::

    IDN VERSION MODE SEND RECV OUTPUT OUTPUT_RBV CONNECTED ERROR RECONNECT
    <n>:SELECT <n>:OUTPUT <n>:STATUS <n>:VOLT <n>:SET_VOLT <n>:CURR ...
    IOC:HEARTBEAT IOC:TOD IOC:STARTTOD IOC:UPTIME

Example
-------
    python hmp_ioc.py --prefix MY:DEVICE: --host 192.168.0.10 --nchannels 4 \
        --list-pvs

    caget -S MY:DEVICE:IDN           # long string, needs -S
    caget MY:DEVICE:CONNECTED
    caget MY:DEVICE:1:VOLT MY:DEVICE:1:STATUS
    caput MY:DEVICE:1:SET_VOLT 3.3
    caput MY:DEVICE:RECONNECT 1      # reopen the connection and re-query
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
        # Find all the alarms whose name begins with name
        for key, alarm in self.alarms.items():
            if key is None or not key.startswith(name):
                continue
            if alarm is None:
                continue
            if alarm.status == status and alarm.severity == severity:
                continue
            await alarm.write(status=status, severity=severity, publish=publish)


class HMPIOC(AlarmGroup):
    """The device level PVs of an HMP supply, and all of its SCPI traffic.

    Subclass it with ``hmp_ioc_class()`` to add the output channels.
    """

    LONG_STR_LEN = 128
    SHORT_STR_LEN = 39
    # A batch of commands ends with *OPC?, whose reply proves the replies to
    # everything before it arrived in step with the commands that asked for them
    OPC_QUERY = '*OPC?\n'
    OPC_REPLY = '1'
    # What RECV reports for a SEND that the device had no reply for, answered
    # with an empty line, or rejected
    RECV_OK = 'OK'
    RECV_NONE = '<no reply>'
    RECV_FAIL = 'FAILED'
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
        alarm_group='device_idn',
        doc='Device identification string (*IDN? response)',
    )
    version = pvproperty(
        value='',
        name='VERSION',
        dtype=ChannelType.STRING,
        read_only=True,
        alarm_group='device_version',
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
        doc='Send raw command to device, answered in RECV',
    )
    recv = pvproperty(
        value='',
        name='RECV',
        dtype=ChannelType.CHAR,
        max_length=LONG_STR_LEN,
        read_only=True,
        doc="Response to the last SEND: the reply for a query, 'OK' for a "
            "command the device accepted but had no reply for, or 'FAILED: why'",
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
        alarm_group='device_output_rbv',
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
        doc='Write any value to reopen the connection and re-query the '
            'device now, ignored in LOCAL mode',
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
            (self.output_rbv, self.parse_enum, ('OFF', 'ON')),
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
    def parse_enum(cls, value, *choices):
        """Map a 0/1 style device reply onto one of the pv's enum strings.

        Returning the string rather than the index lets the caller compare the
        result against the pv's current value to see if it actually changed.
        """
        try:
            return choices[int(value)]
        except (ValueError, IndexError):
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
                    # None, not '', so the caller can tell a command that never
                    # had a reply from a query that answered with nothing
                    replies.append(None)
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
        """Send a command to the device."""
        async with self.devlock:
            return await self._push(command, param, force, channel)

    async def push_update(self, command, param=None, force=False, chan=None):
        """Send a command and read back its effect as one atomic operation.

        Taking the lock once means the polling loop cannot slip in between the
        write and the read back and publish the old state as the new one.  With
        a channel, only that channel is re-read, so a setpoint write does not
        drag the whole device over the wire.
        """
        async with self.devlock:
            reply = await self._push(command, param, force,
                                     chan.channel if chan is not None else None)
            await self._update(chan)
            return reply

    async def _push(self, command, param=None, force=False, channel=None):
        """Send a command, with the device lock already held."""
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
                parsed = parse(value, *args) if parse is not None else value
            except ValueError as ex:
                msg = f'Unexpected {query} response: {ex}'
                logger.warning('%s:%d -- %s', self.host, self.port, msg)
                await self.error.write(self.parse_lstr(msg))
                # Keep the old value but mark it invalid, so it isn't read as fresh
                if (dest.alarm.status != AlarmStatus.READ or
                    dest.alarm.severity != AlarmSeverity.INVALID_ALARM):
                    await dest.write(dest.value,
                                     status=AlarmStatus.READ,
                                     severity=AlarmSeverity.INVALID_ALARM)
                status = False
                continue
            # caproto publishes on every write, so only write on a change to
            # keep monitors and the archiver from seeing the same value at the
            # poll rate.  The timestamp only advances when the value does.
            if (dest.value != parsed or
                dest.alarm.status != AlarmStatus.NO_ALARM or
                dest.alarm.severity != AlarmSeverity.NO_ALARM):
                await dest.write(parsed,
                                 status=AlarmStatus.NO_ALARM,
                                 severity=AlarmSeverity.NO_ALARM)
        return status

    async def update(self, chan=None, fresh=False):
        """Query the device and push the results into the PVs."""
        async with self.devlock:
            return await self._update(chan, fresh)

    async def _update(self, chan=None, fresh=False):
        """Query the device, with the device lock already held."""
        if not self.enabled:
            logger.debug('%s:%d -- query disabled in local mode', self.host, self.port)
            return False

        if fresh:
            # Throw the connection away so the query below has to open a new one
            self.reset()

        if chan is None:
            queries, dests = self.update_queries, self.update_dests
        else:
            # Just the one channel, prefixed by selecting it on the device
            queries = [f'INST OUTP{chan.channel}\n'] + chan.update_queries
            dests = [(None, None, ())] + chan.update_dests

        static = None
        try:
            await self.connect()
            # A fresh connection has to re-read the unchanging values
            if not self.initialized:
                static = await self.query_batch(*self.static_queries)
                self.initialized = True
            reply = await self.query_batch(*queries)
        except Exception as ex:
            msg = self.parse_exc(ex)
            logger.error('Query of %s:%d failed -- %s',
                         self.host, self.port, msg)
            if self.connected.value != 'Disconnected':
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
        if self.connected.value != 'Connected':
            await self.connected.write('Connected',
                                       status=AlarmStatus.NO_ALARM,
                                       severity=AlarmSeverity.NO_ALARM)

        if static is not None:
            if not await self.write_replies(static, self.static_queries,
                                            self.static_dests):
                status = False
        if not await self.write_replies(reply, queries, dests):
            status = False

        if chan is None:
            await self.update_calc()
        else:
            await chan.update_calc()

        # If no errors were thrown on the update then clear the errors
        if status and self.error.value:
            await self.error.write('')

        return status

    @reconnect.putter
    async def reconnect(self, instance, value):
        # Force a new connection, so this also recovers a half open socket and
        # re-reads the static values, then re-query the device
        await self.update(fresh=True)
        return value

    @send.putter
    async def send(self, instance, value):
        try:
            reply = await self.push(value)
        except SkipWrite:
            # push writes why into the error pv, apart from in local mode where
            # it refuses to send anything at all
            reason = self.error.value if self.enabled else 'disabled in local mode'
            logger.error('%s:%d -> %s failed -- %s',
                         self.host, self.port, value, reason)
            await self.recv.write(self.parse_lstr(f'{self.RECV_FAIL}: {reason}'),
                                  status=AlarmStatus.COMM,
                                  severity=AlarmSeverity.MAJOR_ALARM)
            return value

        # push only returns once *OPC? has confirmed the device stayed in step,
        # so a command with no reply of its own was still definitely accepted.
        # Only the first line of a reply is read; a device that answers with
        # more than one will trip the *OPC? check and force a reconnect.
        if reply[0] is None:
            msg = self.RECV_OK
        else:
            msg = reply[0] or self.RECV_NONE
        logger.debug('%s:%d -> %s=%s', self.host, self.port, value, msg)
        # write the response in the recv pv
        await self.recv.write(self.parse_lstr(msg),
                              status=AlarmStatus.NO_ALARM,
                              severity=AlarmSeverity.NO_ALARM)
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
            # The general output affects every channel, so read them all back
            await self.push_update('OUTP:GEN', param=value)
            logger.debug('%s:%d -> OUTP:GEN %s', self.host, self.port, value)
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
        alarm_group='device_select_rbv',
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
        alarm_group='device_output_rbv',
        doc='Channel output state (OUTP:STAT? response, 0 or 1)',
    )
    status = pvproperty(
        value='OFF',
        name='STATUS',
        enum_strings=['OFF', 'SEL', 'INVALID', 'ON'],
        dtype=ChannelType.ENUM,
        read_only=True,
        alarm_group='device_status',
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
        alarm_group='device_volt',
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
        alarm_group='device_set_volt_rbv',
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
        alarm_group='device_volt_min',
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
        alarm_group='device_volt_max',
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
        alarm_group='device_volt_step_rbv',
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
        alarm_group='device_curr',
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
        alarm_group='device_set_curr_rbv',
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
        alarm_group='device_curr_min',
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
        alarm_group='device_curr_max',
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
        alarm_group='device_curr_step_rbv',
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
            (self.select_rbv, HMPIOC.parse_enum, ('OFF', 'ON')),
            (self.output_rbv, HMPIOC.parse_enum, ('OFF', 'ON')),
            (self.volt, HMPIOC.parse_flt, ()),
            (self.set_volt_rbv, HMPIOC.parse_flt, ()),
            (self.volt_step_rbv, HMPIOC.parse_flt, ()),
            (self.curr, HMPIOC.parse_flt, ()),
            (self.set_curr_rbv, HMPIOC.parse_flt, ()),
            (self.curr_step_rbv, HMPIOC.parse_flt, ()),
        ]

    async def update_calc(self):
        value = 'INVALID'
        if self.select_rbv.value == 'OFF':
            value = 'OFF'
        elif self.select_rbv.value == 'ON':
            if self.output_rbv.value =='ON':
                value = 'ON'
            elif self.output_rbv.value =='OFF':
                value = 'SEL'
        if (self.status.value != value or
            self.status.alarm.status != AlarmStatus.NO_ALARM or
            self.status.alarm.severity != AlarmSeverity.NO_ALARM):
            await self.status.write(value,
                                    status=AlarmStatus.NO_ALARM,
                                    severity=AlarmSeverity.NO_ALARM)

    @select.putter
    async def select(self, instance, value):
        await self.parent.push_update('OUTP:SEL', param=value, chan=self)
        logger.debug('%s:%d (chan %d) -> OUTP:SEL %s',
                     self.parent.host, self.parent.port, self.channel, value)
        return value

    @output.putter
    async def output(self, instance, value):
        await self.parent.push_update('OUTP:STAT', param=value, chan=self)
        logger.debug('%s:%d (chan %d) -> OUTP:STAT %s',
                     self.parent.host, self.parent.port, self.channel, value)
        return value

    @set_volt.putter
    async def set_volt(self, instance, value):
        voltage = f'{value:.3f}'
        await self.parent.push_update('VOLT', param=voltage, chan=self)
        logger.debug('%s:%d (chan %d) -> VOLT %s',
                     self.parent.host, self.parent.port, self.channel, voltage)
        return value

    @volt_twk.putter
    async def volt_twk(self, instance, value):
        await self.parent.push_update('VOLT', param=value, chan=self)
        logger.debug('%s:%d (chan %d) -> VOLT %s',
                     self.parent.host, self.parent.port, self.channel, value)
        return value

    @volt_step.putter
    async def volt_step(self, instance, value):
        voltage = f'{value:.3f}'
        await self.parent.push_update('VOLT:STEP', param=voltage, chan=self)
        logger.debug('%s:%d (chan %d) -> VOLT:STEP %s',
                     self.parent.host, self.parent.port, self.channel, voltage)
        return value

    @set_curr.putter
    async def set_curr(self, instance, value):
        current = f'{value:.3f}'
        await self.parent.push_update('CURR', param=current, chan=self)
        logger.debug('%s:%d (chan %d) -> CURR %s',
                     self.parent.host, self.parent.port, self.channel, current)
        return value

    @curr_twk.putter
    async def curr_twk(self, instance, value):
        await self.parent.push_update('CURR', param=value, chan=self)
        logger.debug('%s:%d (chan %d) -> CURR %s',
                     self.parent.host, self.parent.port, self.channel, value)
        return value

    @curr_step.putter
    async def curr_step(self, instance, value):
        current = f'{value:.3f}'
        await self.parent.push_update('CURR:STEP', param=current, chan=self)
        logger.debug('%s:%d (chan %d) -> CURR:STEP %s',
                     self.parent.host, self.parent.port, self.channel, current)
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
