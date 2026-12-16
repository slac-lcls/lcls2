#include "EbAppBase.hh"

#include "Endpoint.hh"
#include "EbEvent.hh"

#include "EbLfServer.hh"
#include "BatchManager.hh"

#include "utilities.hh"

#include "psalg/utils/SysLog.hh"
#include "xtcdata/xtc/Dgram.hh"

#ifndef _GNU_SOURCE
#  define _GNU_SOURCE
#endif
#include <sched.h>
#include <signal.h>
#include <stdlib.h>
#include <stdio.h>
#include <unistd.h>
#include <time.h>
#include <inttypes.h>
#include <climits>
#include <bitset>
#include <atomic>
#include <thread>
#include <chrono>                       // Revisit: Temporary?

using namespace XtcData;
using namespace Pds;
using namespace Pds::Fabrics;
using namespace Pds::Eb;
using json             = nlohmann::json;
using logging          = psalg::SysLog;
using MetricExporter_t = std::shared_ptr<MetricExporter>;
using ms_t             = std::chrono::milliseconds;

static unsigned _ebTimeout(EbParams& prms)
{
  if (prms.kwargs.find("eb_timeout") == prms.kwargs.end())
    prms.kwargs["eb_timeout"] = std::to_string(EB_TMO_MS);

  return std::stoul(prms.kwargs.at("eb_timeout"));
}

EbAppBase::EbAppBase(EbParams&          prms,
                     const std::string& pfx) :
  EventBuilder (_ebTimeout(prms), prms.verbose),
  _transport   (prms.verbose, prms.kwargs),
  _verbose     (prms.verbose),
  _lastPid     (0),
  _bufferCnt   (0),
  _slotCheck   (prms.kwargs.find("eb_slot_check") == prms.kwargs.end() ||
                prms.kwargs.at("eb_slot_check") != "0"),
  _id          (-1),
  _notifySocket{&_context, ZMQ_PUSH},
  _notifyPid   (0),
  _pfx         (pfx),
  _prms        (prms)
{
  // ZMQ socket for reporting errors
  _notifySocket.connect({"tcp://" + _prms.collSrv + ":" + std::to_string(CollectionApp::zmq_base_port + _prms.partition)});
}

EbAppBase::~EbAppBase()
{
  for (auto& region : _region)
  {
    if (region)  free(region);
    region = nullptr;
  }
  _region.clear();
}

int EbAppBase::resetCounters()
{
  _bufferCnt = 0;
  _notifyPid = 0;
  if (_fixupSrc)  _fixupSrc->clear();
  if (_ctrbSrc)   _ctrbSrc ->clear();
  EventBuilder::resetCounters();

  return 0;
}

void EbAppBase::shutdown()
{
  // If connect() ran but the system didn't get into the Connected state,
  // there won't be a Disconnect transition, so disconnect() here
  disconnect();                         // Does no harm if already done

  _transport.shutdown();
}

void EbAppBase::disconnect()
{
  // If configure() ran but the system didn't get into the Configured state,
  // there won't be an Unconfigure transition, so unconfigure() here
  unconfigure();                        // Does no harm if already done

  for (auto link : _links)  _transport.disconnect(link);
  _links.clear();

  _id           = -1;
  _contract     .fill(0);
  _inputs       .fill(0);
  _bufRegSize   .clear();
  _maxBufSize   .clear();
  _maxTrSize    .clear();
}

void EbAppBase::unconfigure()
{
  EventBuilder::clear();
  _slots.clear();
}

int EbAppBase::startConnection(const std::string& ifAddr,
                               std::string&       port,
                               unsigned           nLinks)
{
  int rc = _transport.listen(ifAddr, port, nLinks);
  if (rc)
  {
    logging::error("%s:\n  Failed to initialize %s EbLfServer on %s:%s",
                   __PRETTY_FUNCTION__, "DRP", ifAddr.c_str(), port.c_str());
    return rc;
  }

  return 0;
}

int EbAppBase::_setupMetrics(const MetricExporter_t exporter)
{
  std::map<std::string, std::string> labels{{"instrument", _prms.instrument},
                                            {"partition", std::to_string(_prms.partition)},
                                            {"detname", _prms.alias},
                                            {"alias", _prms.alias},
                                            {"eb", _pfx}};
  exporter->add("EB_RxPdg",  labels, MetricType::Gauge,   [&](){ return _transport.pending(); });
  exporter->add("EB_TxPdg",  labels, MetricType::Gauge,   [&](){ return _transport.posting(); });
  exporter->add("EB_BfInCt", labels, MetricType::Counter, [&](){ return _bufferCnt;           }); // Inbound
  exporter->add("EB_ToEvCt", labels, MetricType::Counter, [&](){ return  timeoutCnt();        });
  exporter->add("EB_FxUpCt", labels, MetricType::Counter, [&](){ return  fixupCnt();          });
  exporter->add("EB_CbMsMk", labels, MetricType::Gauge,   [&](){ return  missing();           });
  exporter->add("EB_EvAge",  labels, MetricType::Gauge,   [&](){ return  eventAge();          });
  exporter->add("EB_dTime",  labels, MetricType::Gauge,   [&](){ return  ebTime();            });

  exporter->constant("EB_EvPlDp", labels, eventPoolDepth());

  exporter->add("EB_EpAlCt", labels, MetricType::Counter, [&](){ return epochAllocCnt(); });
  exporter->add("EB_EpFrCt", labels, MetricType::Counter, [&](){ return epochFreeCnt();  });
  exporter->add("EB_EvAlCt", labels, MetricType::Counter, [&](){ return eventAllocCnt(); });
  exporter->add("EB_EvFrCt", labels, MetricType::Counter, [&](){ return eventFreeCnt();  });
  exporter->add("EB_EvOcCt", labels, MetricType::Gauge,   [&](){ return eventOccCnt();   });
  exporter->add("EB_EpOcCt", labels, MetricType::Gauge,   [&](){ return epochOccCnt();   });

  unsigned nCtrbs = std::bitset<64>(_prms.contributors).count();
  for (auto i = 0u; i < nCtrbs; ++i)
  {
    // Pass loop index by value or it will be out of scope when lambda runs
    labels["ctrb"] = _prms.drps[i];
    exporter->add("EB_arrTime" + std::to_string(i), labels, MetricType::Gauge, [=,this](){ return arrTime(i); });
  }

  _fixupSrc = exporter->histogram("EB_FxUpSc", labels, nCtrbs);
  _ctrbSrc  = exporter->histogram("EB_CtrbSc", labels, nCtrbs); // Revisit: For testing

  return 0;
}

int EbAppBase::connect(unsigned maxEvBuffers, unsigned maxTrBuffers, const MetricExporter_t exporter)
{
  int      rc;
  unsigned nCtrbs = std::bitset<64>(_prms.contributors).count();
  _links        .resize(nCtrbs);
  _region       .resize(nCtrbs);
  _regSize      .resize(nCtrbs);
  _bufRegSize   .resize(nCtrbs);
  _maxTrSize    .resize(nCtrbs);
  _maxBufSize   .resize(nCtrbs);
  _lastPid      .resize(nCtrbs);
  _id           = _prms.id;
  _contract     = _prms.contractors;
  _inputs       = _prms.contractors;

  // Initialize the event builder
  auto duration = _prms.maxEntries;
  _maxEntries   = _prms.maxEntries;
  _maxEvBuffers = (EB_TMO_MS / 1000) * (maxEvBuffers / _prms.maxEntries);
  _maxTrBuffers = maxTrBuffers;
  rc = initialize(_maxEvBuffers + _maxTrBuffers, _maxEntries, nCtrbs, duration);
  if (rc)  return rc;

  if (exporter)
  {
    rc = _setupMetrics(exporter);
    if (rc)  return rc;
  }

  rc = linksConnect(_transport, _links, _id, "DRP");
  if (rc)  return rc;

  return 0;
}

int EbAppBase::configure()
{
  int rc = _linksConfigure(_prms, _links, "DRP");
  if (rc)  return rc;

  // Code added here involving the links must be coordinated with the other side

  return 0;
}

int EbAppBase::_linksConfigure(const EbParams&            prms,
                               std::vector<EbLfSvrLink*>& links,
                               const char*                peer)
{
  for (auto link : links)
  {
    auto   t0{std::chrono::steady_clock::now()};
    int    rc;
    size_t regEntrySize; // Trigger data size on TEB, max_ev_size[drpId] on MEB
    if ( (rc = link->prepare(&regEntrySize, peer)) )
    {
      logging::error("%s:\n  Failed to prepare link with %s ID %d",
                     __PRETTY_FUNCTION__, peer, link->id());
      return rc;
    }

    unsigned rmtId     = link->id();
    size_t regSize     = regEntrySize * prms.numBuffers[rmtId];
    _bufRegSize[rmtId] = regSize;
    _maxBufSize[rmtId] = regEntrySize;
    _maxTrSize[rmtId]  = prms.maxTrSize[rmtId];
    regSize           += _maxTrBuffers * _maxTrSize[rmtId];  // Ctrbs don't have a transition space

    // Reallocate the region if the required size has changed
    if (regSize != _regSize[rmtId])
    {
      if (_region[rmtId])  free(_region[rmtId]);

      _region[rmtId] = allocRegion(regSize);
      if (!_region[rmtId])
      {
        logging::error("%s:\n  "
                       "No memory found for Input MR for %s ID %d of size %zd",
                       __PRETTY_FUNCTION__, peer, rmtId, regSize);
        return ENOMEM;
      }
      _regSize[rmtId] = regSize;

      logging::info("Allocated %.1f GB region for %u transitions of %zu B and %u buffers of %zu B for inbound link with %3s ID %d",
                    double(regSize)/1e9, _maxTrBuffers, _maxTrSize[rmtId], prms.numBuffers[rmtId], regEntrySize, peer, rmtId);
    }

    if ( (rc = link->setupMr(_region[rmtId], regSize, peer)) )
    {
      logging::error("%s:\n  Failed to set up Input MR for %s ID %d, "
                     "%p:%p, size %zd", __PRETTY_FUNCTION__, peer, rmtId,
                     _region[rmtId], static_cast<char*>(_region[rmtId]) + regSize, regSize);
      return rc;
    }

    _slots.resize(rmtId, prms.numBuffers[rmtId] + _maxTrBuffers);

    auto t1{std::chrono::steady_clock::now()};
    auto dT{std::chrono::duration_cast<ms_t>(t1 - t0).count()};
    auto rs = _regSize[rmtId];                // Size of the whole MR
    auto rb = _region[rmtId];                 // Batch/buffer space
    auto rt = (char*)rb + _bufRegSize[rmtId]; // Transition space
    auto re = (char*)rb + rs;                 // End
    logging::info("Inbound  link with %3s ID %2d, %10p : %10p : %10p (%08zx), configured in %4lu ms",
                  peer, rmtId, rb, rt, re, rs, dT);
  }

  return 0;
}

int EbAppBase::process()
{
  int rc;

  // Pend for an input datagram and pass it to the event builder
  fi_cq_data_entry cqEntry;
  const int msTmo = 100;
  if ( (rc = _transport.pend(&cqEntry, msTmo)) < 0)
  {
    if (rc == -FI_EAGAIN)
    {
      // This is called when contributions have ceased flowing
      EventBuilder::expired();          // Time out incomplete events
    }
    else if (rc != -FI_ENOTCONN) [[unlikely]]
      logging::error("%s:\n  pend() error %d (%s)",
                     __PRETTY_FUNCTION__, rc, strerror(-rc));
    return rc;
  }

  uint64_t       data = cqEntry.data;
  unsigned       src  = ImmData::src(data);
  if (src >= _links.size()) [[unlikely]]
  {
    logging::critical("Invalid DRP ID %u (>= %zu) in immediate data %08lx",
                      src, _links.size(), data);
    abort();
  }
  // A remote write may complete without a link context; check only when it has one
  auto arrLnk = static_cast<const EbLfLink*>(cqEntry.op_context);
  if (arrLnk && (arrLnk->id() != src)) [[unlikely]]
  {
    logging::critical("Immediate data %08lx claims DRP ID %u but arrived on the link with DRP ID %u",
                      data, src, arrLnk->id());
    abort();
  }
  EbLfSvrLink*   lnk = _links[src];
  unsigned       flg = ImmData::flg(data);
  unsigned       idx = ImmData::idx(data);
  size_t         ofs;
  void*          end;
  const EbDgram* idg;
  if (ImmData::buf(flg) == ImmData::Buffer)
  {
    ofs = idx * _maxBufSize[src];                   // In batch/buffer region
    idg = static_cast<EbDgram*>(lnk->lclAdx(ofs));  // Or, (char*)(_region[src]) + ofs;
    // idg is first dgram in batch; set end to end of region if idg is within 1 batch size of it
    end = idx < _prms.numBuffers[src] - _maxEntries ? (char*)idg + _maxEntries * _maxBufSize[src]
                                                    : (char*)_region[src] + _bufRegSize[src];
  } else {                                          // Transition region
    ofs = _bufRegSize[src] + idx * _maxTrSize[src]; // Tr region for non-selected EB is after batch/buffer region
    idg = static_cast<EbDgram*>(lnk->lclAdx(ofs));  // Or, (char*)(_region[src]) + ofs;
    end = (char*)idg + _maxTrSize[src];
  }

  // "Non-selected" TEBs receive only single dgrams that are transitions needing
  // to have their EOL flag set to avoid the EB iterating to the next buffer.
  // This isn't done on the DRPs since these dgrams are also sent to the
  // "selected" TEB, which must not be caused to stop iterating over its batch
  // prematurely.  MEBs receive only single dgrams that are the source data,
  // which shouldn't be modified, so we userp the NoResponse bit (which isn't
  // used by MEBs) to indicate it should be done here.
  if (ImmData::rsp(flg) == ImmData::NoResponse)  idg->setEOL();

  auto print = false;
  if (src != idg->xtc.src.value()) [[unlikely]]
  {
    logging::critical("%s:\n  Link src (%d) != dgram src (%d)",
                      __PRETTY_FUNCTION__, src, idg->xtc.src.value());
    print = true;
  }
  auto sz = sizeof(*idg) + idg->xtc.sizeofPayload();
  if (ImmData::buf(flg) == ImmData::Buffer)
  {
    if (idx >= _prms.numBuffers[src]) [[unlikely]]
    {
      logging::critical("%s:\n  Buffer index from DRP %d is out of range 0:%u: %u",
                        __PRETTY_FUNCTION__, src, _prms.numBuffers[src], idx);
      print = true;
    }
    if ((idg < _region[src]) || (end > ((char*)_region[src] + _bufRegSize[src]))) [[unlikely]]
    {
      logging::critical("%s:\n  Buffer %p:%p falls outside of region limits %p:%p",
                        __PRETTY_FUNCTION__, idg, end, _region[src], (char*)_region[src] + _bufRegSize[src]);
      print = true;
    }
    if (sz > _maxBufSize[src]) [[unlikely]]
    {
      logging::critical("%s:\n  Buffer's dgram %p, size %u overruns buffer of size %zu",
                        __PRETTY_FUNCTION__, idg, sz, _maxBufSize[src]);
      print = true;
    }
  }
  else
  {
    if (idx >= _maxTrBuffers) [[unlikely]]
    {
      logging::critical("%s:\n  Transition buffer index from DRP %d is out of range 0:%u: %u",
                        __PRETTY_FUNCTION__, src, _maxTrBuffers, idx);
      print = true;
    }
    if ((idg < (void*)((char*)_region[src] + _bufRegSize[src])) || (end > ((char*)_region[src] + _regSize[src]))) [[unlikely]]
    {
      logging::critical("%s:\n  Transition dgram %p:%p falls outside of region limits %p:%p",
                        __PRETTY_FUNCTION__, idg, end,
                        (char*)_region[src] + _bufRegSize[src], (char*)_region[src] + _regSize[src]);
      print = true;
    }
    if (sz > _maxTrSize[src]) [[unlikely]]
    {
      logging::critical("%s:\n  Transition dgram %p, size %u overruns buffer of size %zu",
                        __PRETTY_FUNCTION__, idg, sz, _maxTrSize[src]);
      print = true;
    }
  }
  if (idg->pulseId() <= _lastPid[src]) [[unlikely]]
  {
    logging::critical("%s:\n  Pulse ID from DRP %u did not advance: %014lx <= %014lx, ts %u.%09u",
                      __PRETTY_FUNCTION__, src, idg->pulseId(), _lastPid[src], idg->time.seconds(), idg->time.nanoseconds());
    print = true;
  }
  _lastPid[src] = idg->pulseId();

  if (_ctrbSrc)  _ctrbSrc->observe(double(src)); // Revisit: For testing

  if (print || (_verbose >= VL_BATCH)) [[unlikely]]
  {
    unsigned    env = idg->env;
    uint64_t    pid = idg->pulseId();
    unsigned    ctl = idg->control();
    const char* svc = TransitionId::name(idg->service());
    fprintf(stderr, "EbAp rcvd %9lu %12s[%8u]   @ "
            "%16p, ctl %02x, pid %014lx, env %08x,            src %2u, data %08lx, lnk[%2u] %p, ID %2u\n",
            _bufferCnt, svc, idx, idg, ctl, pid, env, idg->xtc.src.value(), data, src, lnk, lnk->id());
    if (print)
    {
      if (ImmData::buf(flg) == ImmData::Buffer)
        dumpEntries(idg, _maxBufSize[src], _maxEntries, _region[src], (char*)_region[src] + _bufRegSize[src], idx);
      abort();
    }
  }

  auto svc = idg->service();
  if (svc != XtcData::TransitionId::L1Accept) {
    auto base = (ImmData::buf(flg) == ImmData::Buffer) ?           0      : _bufRegSize[src];
    auto size = (ImmData::buf(flg) == ImmData::Buffer) ? _maxBufSize[src] : _maxTrSize[src];
    if (svc != XtcData::TransitionId::SlowUpdate) {
      logging::info("EbAppBase  saw %12s @ %u.%09u (%014lx) from DRP ID %2u @ %16p (%08zx + %2u * %08zx)",
                    XtcData::TransitionId::name(svc),
                    idg->time.seconds(), idg->time.nanoseconds(),
                    idg->pulseId(), src, idg, base, idx, size);
    }
    else {
      logging::debug("EbAppBase  saw %12s @ %u.%09u (%014lx) from DRP ID %2u @ %16p (%08zx + %2u * %08zx)",
                     XtcData::TransitionId::name(svc),
                     idg->time.seconds(), idg->time.nanoseconds(),
                     idg->pulseId(), src, idg, base, idx, size);
    }
  }

  if (ImmData::buf(flg) == ImmData::Buffer && !accepting(src, idx, idg)) [[unlikely]]
  {
    _slots.dump(_pfx.c_str());
    abort();
  }
  if (_slotCheck)  _claim(src, idg, end, data);

  // Tr space bufSize value is irrelevant since idg has EOL set in that case
  EventBuilder::process(idg, _maxBufSize[src], data, end);

  ++_bufferCnt;

  return 0;
}

// Buffer slots first, then transition slots
size_t EbAppBase::_slot(unsigned src, const EbDgram* dg) const
{
  auto ofs = size_t((const char*)dg - (const char*)_region[src]);
  return ofs < _bufRegSize[src] ? ofs / _maxBufSize[src]
                                : _prms.numBuffers[src] + (ofs - _bufRegSize[src]) / _maxTrSize[src];
}

// Every entry of an arriving batch must land in a slot no pending event holds
void EbAppBase::_claim(unsigned src, const EbDgram* idg, const void* end, uint32_t imm)
{
  auto dg = idg;
  for (unsigned i = 0; i < _maxEntries; ++i)
  {
    auto slot = _slot(src, dg);
    if (slot >= _slots.size(src)) [[unlikely]]
    {
      logging::critical("%s:\n  DRP %u dgram %p, pid %014lx is in slot %zu, beyond the %zu tracked",
                        __PRETTY_FUNCTION__, src, dg, dg->pulseId(), slot, _slots.size(src));
      _slots.dump(_pfx.c_str());
      abort();
    }
    auto held = _slots.claim(src, slot, dg->pulseId(), imm);
    if (held != SlotTracker::Free) [[unlikely]]
    {
      logging::critical("%s:\n  DRP %u wrote %s pid %014lx into slot %zu, still held by pending pid %014lx, imm %08x",
                        __PRETTY_FUNCTION__, src, TransitionId::name(dg->service()), dg->pulseId(),
                        slot, SlotTracker::pid(held), imm);
      _slots.dump(_pfx.c_str());
      abort();
    }
    if (dg->isEOL() || (slot >= _prms.numBuffers[src]))  break; // Transitions are single
    dg = reinterpret_cast<const EbDgram*>(reinterpret_cast<const char*>(dg) + _maxBufSize[src]);
    if (dg >= end)  break;
  }
}

// Each contribution must still hold the event's pulse ID; its slot is then free for reuse
void EbAppBase::retiring(const EbEvent* event)
{
  if (!_slotCheck)  return;

  auto pid = event->sequence();
  auto chk = [&](const EbDgram* const* ctrb)
  {
    auto dg   = *ctrb;
    auto src  = dg->xtc.src.value();
    auto slot = src < _links.size() ? _slot(src, dg) : SIZE_MAX;
    if ((dg->pulseId() != pid) || (slot >= _slots.size(src))) [[unlikely]]
    {
      logging::critical("%s:\n  Contribution %p of event %014lx now holds pid %014lx, src %u, slot %zu",
                        __PRETTY_FUNCTION__, dg, pid, dg->pulseId(), src, slot);
      _slots.dump(_pfx.c_str());
      throw "Fatal: contribution overwritten before retirement";
    }
    auto held = _slots.release(src, slot);
    if (SlotTracker::pid(held) != pid) [[unlikely]]
    {
      logging::critical("%s:\n  Slot %zu of DRP %u was claimed by pid %014lx, not by retiring event %014lx",
                        __PRETTY_FUNCTION__, slot, src, SlotTracker::pid(held), pid);
      _slots.dump(_pfx.c_str());
      throw "Fatal: slot claimed by another event";
    }
  };
  for (auto ctrb = event->begin();  ctrb != event->end();  ++ctrb)  chk(ctrb);
  for (auto ctrb = event->obegin(); ctrb != event->oend(); ++ctrb)  chk(ctrb);
}

void EbAppBase::post(const EbDgram* const* begin, const EbDgram** const end)
{
  for (auto pdg = begin; pdg < end; ++pdg)
  {
    auto     idg = *pdg;
    unsigned dst = idg->xtc.src.value();
    if (dst >= _links.size()) [[unlikely]]
    {
      logging::critical("%s:\n  Invalid DRP ID %u (>= %zu)",
                        __PRETTY_FUNCTION__, dst, _links.size());
      abort();
    }
    auto     lnk = _links[dst];
    size_t   ofs = lnk->lclOfs(idg);
    unsigned idx = (ofs - _bufRegSize[dst]) / _maxTrSize[dst];
    uint64_t imm = ImmData::value(ImmData::NoResponse_Transition, _id, idx);

    if (idx >= _maxTrBuffers) [[unlikely]]
    {
      logging::critical("%s:\n  Transition buffer index for DRP %d is out of range 0:%u: %u",
                        __PRETTY_FUNCTION__, dst, _maxTrBuffers, idx);
      abort();
    }
    if (_verbose >= VL_EVENT) [[unlikely]]
      fprintf(stderr, "EbAp posts transition buffer index %u to DRP %2u, %08lx\n",
              idx, dst, imm);

    int rc = lnk->post(imm);
    if (rc) [[unlikely]]
    {
      if (rc == -FI_ETIMEDOUT)          // Losing the index would leak a transition buffer
      {
        logging::critical("%s:\n  DRP %u stopped taking transition buffer indices",
                          __PRETTY_FUNCTION__, dst);
        abort();
      }
      logging::error("%s:\n  Failed to post transition buffer index %u to DRP %u: rc %d, imm %08lx",
                     __PRETTY_FUNCTION__, idx, dst, rc, imm);
    }
  }
}

void EbAppBase::trim(unsigned dst)
{
  for (unsigned group = 0; group < _contract.size(); ++group)
  {
    _contract[group]  &= ~(1ull << dst);
    //_receivers[group] &= ~(1 << dst);
  }
}

// Show the entries around a contribution in its DRP's batch region
void EbAppBase::dumpNeighbors(const EbDgram* contrib) const
{
  unsigned src = contrib->xtc.src.value();
  if (src >= _region.size())  return;
  auto base = static_cast<const char*>(_region[src]);
  auto end  = base + _bufRegSize[src];
  auto ctrb = reinterpret_cast<const char*>(contrib);
  if ((ctrb < base) || (ctrb >= end))  return; // A transition buffer
  unsigned idx   = (ctrb - base) / _maxBufSize[src];
  unsigned first = idx > _maxEntries ? idx - _maxEntries : 0;
  fprintf(stderr, "DRP %u entries around [%u]:\n", src, idx);
  dumpEntries(base + first * _maxBufSize[src], _maxBufSize[src], 2 * _maxEntries + 1, base, end, first);
}

uint64_t EbAppBase::inputs(const EbDgram* ctrb) const
{
  uint64_t inputs = 0;
  for (uint16_t groups = ctrb->readoutGroups(); groups; groups &= groups - 1)
    inputs |= _inputs[__builtin_ctz(groups)];
  return inputs;
}

uint64_t EbAppBase::contract(const EbDgram* ctrb) const
{
  // This method is called when the event is created, which happens when the event
  // builder recognizes the first contribution.  This contribution contains
  // information from the L1 trigger that identifies which readout groups are
  // involved.  This routine can thus look up the expected list of contributors
  // (the contract) to the event for each of the readout groups and logically OR
  // them together to provide the overall contract.  The list of contributors
  // participating in each readout group is provided at configuration time.

  uint64_t contract = 0;
  uint16_t groups   = ctrb->readoutGroups();

  while (groups)
  {
    unsigned group = __builtin_ffs(groups) - 1;
    groups &= ~(1 << group);

    contract |= _contract[group];
  }
  return contract;
}

void EbAppBase::fixup(EbEvent* event, unsigned srcId)
{
  // A missing contributor that isn't trigger input leaves the trigger decision intact
  if (event->inputs() & (1ull << srcId))  event->damage(Damage::DroppedContribution);

  // Alert user to missing contribution(s) for one event only
  if (!_notifyPid)
  {
    _notifyPid = event->sequence();
    auto msg(std::string(_pfx) + " didn't hear from:");
    json jmsg = createAsyncErrMsg(_prms.alias, msg);
    _notifySocket.send(jmsg.dump());
  }
  if (event->sequence() == _notifyPid)
  {
    json jmsg = createAsyncErrMsg(_prms.alias, _prms.drps[srcId]);
    _notifySocket.send(jmsg.dump());
  }

  if (fixupCnt() + timeoutCnt() < 50)
  {
    time_t now;  time (&now);   // Current time
    logging::error("%s, %014lx, size %zu is missing src %u (%s) @ %s",
                   TransitionId::name(event->creator()->service()),
                   event->sequence(), event->size(), srcId,
                   _prms.drps[srcId].c_str(), ctime(&now));
  }
  else if (fixupCnt() + timeoutCnt() == 50) {
    auto msg("Too many events missing a contribution.  Going quiet.");
    json jmsg = createAsyncErrMsg(_prms.alias, msg);
    _notifySocket.send(jmsg.dump());
    //logging::critical("Aborting due to too many event fix-ups (%u) and/or time-outs (%u)",
    //                  fixupCnt(), timeoutCnt());
    //abort();
  }

  if (_fixupSrc)  _fixupSrc->observe(double(srcId));
}
