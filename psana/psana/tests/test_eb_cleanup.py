"""Exercise real EB batching/cleanup and transition packing with controlled MPI.

Only the transport and incoming batch managers are simulated. Real datagrams,
StepHistory, repack_for_bd, and EventBuilderNode.start handle every packet.
"""

from collections import deque
import logging
from types import SimpleNamespace as NS

import pytest

from psana.dgramedit import DgramEdit
from psana.psexp import node, TransitionId
from psana.psexp.packet_footer import PacketFooter


def pack(packets):
    footer = PacketFooter(n_packets=len(packets))
    for index, packet in enumerate(packets):
        footer.set_size(index, len(packet))
    return bytearray().join(packets) + footer.footer


def services(packet, configs):
    # Verify the envelope explicitly: the compatibility decoder also accepts
    # legacy unwrapped packets, which must not hide a missing pack() here.
    envelope = PacketFooter(view=packet).split_packets()
    assert len(envelope) == 2
    assert not envelope[1]
    bd = node.BigDataNode.__new__(node.BigDataNode)
    smd_packet, gpu_packet = bd._unpack_batch(packet)
    assert not gpu_packet
    assert bytes(smd_packet) == bytes(envelope[0])
    result = []
    for event in PacketFooter(view=smd_packet).split_packets():
        streams = PacketFooter(view=event).split_packets()
        assert len(streams) == len(configs)
        values = [node.Dgram(view=view, config=config, offset=0).service()
                  for view, config in zip(streams, configs)]
        assert len(set(values)) == 1
        result.append(values[0])
    return result


class Request:
    def Wait(self):
        pass


class Transport:
    def __init__(self, n_bds, queued, order):
        self.n_bds, self.queued, self.order = n_bds, queued, order
        self.ready = deque()
        self.delayed = deque()
        self.awaiting_response = set()

    def begin_run(self):
        assert not self.ready and not self.delayed and not self.awaiting_response
        count = {"none": 0, "some": max(1, self.n_bds - 1),
                 "all": self.n_bds}[self.queued]
        self.ready.extend(range(1, count + 1))
        self.delayed.extend(range(count + 1, self.n_bds + 1))
        self.messages = {rank: [] for rank in range(1, self.n_bds + 1)}

    def Get_size(self):
        return self.n_bds + 1

    def Iprobe(self, source):
        return bool(self.ready)

    def Irecv(self, buffer, source):
        if self.ready:
            rank = self.ready.popleft()
        else:
            assert self.delayed, "Receive would block: no BD can send a request"
            rank = (self.delayed.pop() if self.order == "reverse"
                    else self.delayed.popleft())
        assert rank not in self.awaiting_response
        self.awaiting_response.add(rank)
        buffer[:] = 0
        buffer[0] = rank
        return Request()

    def Isend(self, buffer, dest):
        assert dest in self.awaiting_response, "Response without received request"
        self.awaiting_response.remove(dest)
        packet = bytes(buffer)
        self.messages[dest].append(packet)
        if packet:
            # A fast BD's follow-up can precede another BD's first request.
            if self.order == "eager":
                self.ready.appendleft(dest)
            else:
                self.delayed.append(dest)
        return Request()


@pytest.fixture(scope="module")
def packets():
    config_edit = DgramEdit(transition_id=TransitionId.Configure, ts=0, bufsize=1024)
    configs = [config_edit.get_dgram()] * 2
    events = {}
    for ts, service in enumerate([TransitionId.L1Accept, TransitionId.EndStep,
                                  TransitionId.EndRun], start=1):
        edit = DgramEdit(config_dgramedit=config_edit, transition_id=service,
                         ts=ts, bufsize=1024)
        dgram = bytes(edit.get_pydgram().as_memoryview())
        events[service] = pack([dgram] * len(configs))
    return configs, events


@pytest.mark.parametrize("n_bds", [1, 2, 3, 4])
@pytest.mark.parametrize("queued", ["none", "some", "all"])
@pytest.mark.parametrize("order", ["eager", "delayed", "reverse"])
@pytest.mark.parametrize("batch_kind", ["empty", "data", "final"])
@pytest.mark.parametrize("destination", [0, 1], ids=["any_bd", "explicit_bd"])
def test_cleanup_delivers_final_transitions(monkeypatch, packets, n_bds, queued,
                                            order, batch_kind, destination):
    monkeypatch.delenv("PS_EB_BYPASS_BD", raising=False)
    configs, events = packets
    final_services = ([TransitionId.EndStep, TransitionId.EndRun]
                      if batch_kind == "final" else [])
    data_services = [TransitionId.L1Accept] + final_services
    transport = Transport(n_bds, queued, order)
    fake_mpi = NS(ANY_SOURCE=-1, REQUEST_NULL=Request(), Status=lambda: None,
                  Request=NS(Waitall=lambda requests, statuses: None))
    monkeypatch.setattr(node, "MPI", fake_mpi, raising=False)

    # Reuse the communicator for two runs; no request may leak across runs.
    for _ in range(2):
        transport.begin_run()
        eb = node.EventBuilderNode.__new__(node.EventBuilderNode)
        eb.comms = NS(bd_comm=transport, bd_size=n_bds + 1, world_rank=1)
        eb.dsparms = NS(smd_callback=0)
        eb.configs = configs
        eb.step_hist = node.StepHistory(n_bds + 1, len(configs))
        eb.logger = logging.getLogger(__name__)
        eb.wait_bd_gauge = eb.rate_gauge = NS(set=lambda value: None)
        eb._reset_eb_chunk_stats()
        eb._prepare_bd_read_stats(-1, n_bds)
        eb._log_chunk_stats = lambda chunk_id: None

        def batches():
            if batch_kind != "empty":
                data = pack([events[service] for service in data_services])
                steps = pack([events[service] for service in final_services])
                yield ({destination: (data, [len(data)])}, {},
                       {destination: (steps, [len(steps)])})

        eb._batch_managers = lambda: iter([NS(batches_with_gpu=batches)])
        eb.start()

        all_services = []
        for messages in transport.messages.values():
            assert messages[-1] == b""
            assert messages.count(b"") == 1
            received = [service for packet in messages[:-1]
                        for service in services(packet, configs)]
            assert [service for service in received
                    if service != TransitionId.L1Accept] == final_services
            all_services.extend(received)
        assert all_services.count(TransitionId.L1Accept) == (batch_kind != "empty")
        assert not transport.ready
        assert not transport.delayed
        assert not transport.awaiting_response
