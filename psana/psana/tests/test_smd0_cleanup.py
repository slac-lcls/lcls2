"""Run the real Smd0 loop with controlled EB request arrival order.

Transport and SMD input are simulated; StepHistory and Smd0.start are real.
Packing includes the production format's footer even for empty step history.
These are protocol regressions, not a hardware deadlock reproduction.
"""

from collections import deque
import logging
from types import SimpleNamespace as NS

import pytest

from psana.psexp import node
from psana.psexp.packet_footer import PacketFooter


class Request:
    def Wait(self):
        pass

    def Test(self):
        return False


class Transport:
    def __init__(self, n_ebs, order):
        self.ready = deque(range(1, n_ebs + 1))
        self.delayed = deque()
        self.awaiting_response = set()
        self.messages = {rank: [] for rank in range(1, n_ebs + 1)}
        self.received = []
        self.order = order

    def Iprobe(self, source):
        if self.order == "eager" and self.delayed:
            self.ready.extend(self.delayed)
            self.delayed.clear()
        return bool(self.ready)

    def Irecv(self, buffer, source):
        if self.ready:
            rank = self.ready.popleft()
        else:
            assert self.delayed, "Receive would block: no EB can send a request"
            rank = (self.delayed.pop() if self.order == "reverse"
                    else self.delayed.popleft())
        assert rank not in self.awaiting_response
        self.awaiting_response.add(rank)
        self.received.append(rank)
        buffer[0] = rank
        return Request()

    def Isend(self, buffer, dest):
        assert dest in self.awaiting_response, "Response without received request"
        self.awaiting_response.remove(dest)
        packet = bytes(buffer)
        self.messages[dest].append(packet)
        if packet:
            payload = bytes(PacketFooter(view=packet).split_packets()[0])
            # An EB working on a data chunk is slower than one processing
            # only final transitions (or a footer-only packet).
            target = self.delayed if payload.startswith(b"data") else self.ready
            target.append(dest)
        return Request()


class Input:
    def __init__(self, n_chunks, empty_packet):
        self.n_chunks = n_chunks
        self.empty_packet = empty_packet
        self.index = 0
        self.cleanup_checks = []
        self.dsparms = NS(intg_stream_id=-1)

    def show(self, stream, step_buf):
        return memoryview(bytes([self.index]))

    def found_endrun(self):
        return False

    def repack_parallel(self, missing, rank, only_steps=0, **kwargs):
        payload = bytes(missing[0])
        if only_steps:
            self.cleanup_checks.append(rank)
            # Deliberately exercise the optional no-send branch too. The real
            # packer currently keeps its footer even when payload is empty.
            if self.empty_packet and not payload:
                return bytearray()
        else:
            payload = b"data" + payload + bytes(self.show(0, True))
        footer = PacketFooter(n_packets=1)
        footer.set_size(0, len(payload))
        return bytearray(payload) + footer.footer

    def chunks(self):
        for self.index in range(1, self.n_chunks + 1):
            yield self.index


@pytest.mark.parametrize("n_ebs", [1, 2, 3, 4])
@pytest.mark.parametrize("order", ["eager", "delayed", "reverse"])
@pytest.mark.parametrize("empty_packet", [False, True], ids=["footer", "empty"])
@pytest.mark.parametrize("chunk_case", ["none", "partial", "full"])
def test_cleanup_checks_each_eb_once(monkeypatch, n_ebs, order, empty_packet,
                                    chunk_case):
    n_chunks = {"none": 0, "partial": max(1, n_ebs - 1),
                "full": 2 * n_ebs}[chunk_case]
    transport = Transport(n_ebs, order)
    smd = Input(n_chunks, empty_packet)
    fake_mpi = NS(ANY_SOURCE=-1, REQUEST_NULL=Request(), Status=lambda: None,
                  Request=NS(Waitall=lambda requests, statuses: None))
    monkeypatch.setattr(node, "MPI", fake_mpi, raising=False)
    # Avoid metrics-server/global configuration; execute the actual Smd0 code.
    smd0 = node.Smd0.__new__(node.Smd0)
    smd0.comms = NS(smd_size=n_ebs + 1, n_smd_nodes=n_ebs, smd_comm=transport,
                    comm=NS(Irecv=lambda *args, **kwargs: Request()))
    smd0.smdr_man = NS(smdr=smd, dsparms=smd.dsparms, chunks=smd.chunks,
                      n_files=1, got_events=1,
                      pop_read_stats=lambda: ([], []))
    smd0.step_hist = node.StepHistory(n_ebs + 1, 1)
    smd0.logger = logging.getLogger(__name__)
    smd0._eb_wait_s = []
    smd0.wait_gauge = smd0.rate_gauge = NS(set=lambda value: None)
    smd0.start()

    assert sorted(smd.cleanup_checks) == list(range(1, n_ebs + 1))
    expected_steps = bytes(range(1, n_chunks + 1))
    for packets in transport.messages.values():
        assert packets[-1] == b""
        assert packets.count(b"") == 1
        seen_steps = bytearray()
        for packet in packets[:-1]:
            payload = bytes(PacketFooter(view=packet).split_packets()[0])
            seen_steps.extend(payload[4:] if payload.startswith(b"data") else payload)
        assert seen_steps == expected_steps
    assert not transport.ready
    assert not transport.delayed
    assert not transport.awaiting_response
