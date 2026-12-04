#pragma once

// The Jungfrau's payload layout and the per-element policy that reassembles and
// calibrates it, shared by Gpu::Jungfrau and its simulator

#include "ReaderKernels.cuh"
#include "gpuUtils.hh"

#include "drp/JungfrauData.hh"          // Wire format: packets, headers, geometry
#include "drp/JungfrauDef.hh"           // The Names the raw block is recorded under
#include "psalg/utils/SysLog.hh"
#include "xtcdata/xtc/DescData.hh"

#include <cstddef>                      // For offsetof

namespace Drp {
  namespace Gpu {

// The payload is AxiStream Batcher formatted, and batched twice:
//
//   tdest 0         : the TimingHeader
//   tdest 1         : auxiliary timing
//   tdest 2         : module 0's data
//   tdest 3         : the firmware's timing message, not read  (AppLane.vhd)
//   tdest 4, 5, ... : modules 1, 2, ...        (see Drp::Jungfrau::_event)
//
// and each module's sub-frame is a batch of UDP packets, each a JungfrauData::Header
// whose packetnum, not its position, says where its pixels belong.
namespace JungfrauLayout {
  constexpr unsigned ModulePixels   { JungfrauData::PixelNum };
  constexpr unsigned PacketNum      { JungfrauData::PacketNum };
  constexpr unsigned PixelPerPacket { JungfrauData::PixelPerPacket };
  // Gain is the top 2 bits of each 16-bit pixel, as in Drp::Jungfrau::_countNumHotPixels()
  constexpr unsigned RangeOffset    { 14 };
  constexpr unsigned RangeBits      {  2 };
  constexpr unsigned NRanges        {  4 };
  constexpr unsigned FirstDataTdest {  2 };
  constexpr unsigned TimingMsgTdest {  3 };

  hostFunc deviceFunc
  inline unsigned tdestOfModule(unsigned module)
  { return module == 0 ? FirstDataTdest : module + 3; }

  // The highest tdest in use, plus one
  hostFunc deviceFunc
  inline unsigned subframeCount(unsigned nModules)
  {
    auto const last = tdestOfModule(nModules - 1);
    return (last > TimingMsgTdest ? last : TimingMsgTdest) + 1;
  }
} // JungfrauLayout

// Raw block of one module, as Drp::JungfrauDef declares it: raw u16 [1][512][1024], then
// the scalars packed with no padding (DescData), so the u32s are unaligned
namespace JungfrauRawLayout {
  constexpr size_t FrameCnt       { JungfrauData::FrameSize };
  constexpr size_t Timestamp      { FrameCnt       + sizeof(uint64_t) };
  constexpr size_t HotPixelThresh { Timestamp      + sizeof(uint64_t) };
  constexpr size_t NumHotPixels   { HotPixelThresh + sizeof(uint16_t) };
  constexpr size_t MaxHotPixels   { NumHotPixels   + sizeof(uint32_t) };
  constexpr size_t Bytes          { MaxHotPixels   + sizeof(uint32_t) };
} // JungfrauRawLayout

// Describes one module's raw block, which the kernel filled, frame and scalars alike
inline void describeJungfrauRaw(XtcData::Xtc& xtc, const void* bufEnd,
                                XtcData::NamesLookup& namesLookup, XtcData::NamesId namesId)
{
  using namespace XtcData;
  CreateData data(xtc, bufEnd, namesLookup, namesId);
  unsigned shape[MaxRank] = { 1, JungfrauData::Rows, JungfrauData::Cols };
  data.set_array_shape(JungfrauDef::raw, shape);
  for (unsigned i = JungfrauDef::frame_cnt; i <= JungfrauDef::maxHotPixels; ++i)
    data.reserve_value(i);
  if (data.shapesdata().data().sizeofPayload() != JungfrauRawLayout::Bytes) {
    psalg::SysLog::critical("Jungfrau: Names describe %u B of raw, the kernel writes %zu",
                            data.shapesdata().data().sizeofPayload(), JungfrauRawLayout::Bytes);
    abort();
  }
}

// Drp::Jungfrau's hot-pixel settings, in pinned memory the host refreshes at each step
struct JungfrauHotPixelCfg
{
  uint16_t threshold;
  uint32_t maxHotPixels;
  bool     inFixedGain;
};

// Per-event counters for summing numHotPixels across blocks; zero between events
struct JungfrauHotPixelCtr
{
  unsigned count;
  unsigned blocksDone;
};

template <typename T>
static __device__ inline void _storeBytes(uint8_t* dst, T value)
{
  for (unsigned i = 0; i < sizeof(T); ++i)  dst[i] = uint8_t(value >> (8 * i));
}

template <typename T>
static __device__ inline T _loadHalves(uint8_t const* src)  // 2-byte-packed header fields
{
  auto const halves = (uint16_t const*)src;
  T value{0};
  for (unsigned i = 0; i < sizeof(T) / 2; ++i)  value |= T(halves[i]) << (16 * i);
  return value;
}

// A packet header's Damage bits: framenum and timestamp against ref's (null: no reference),
// moduleID against the configured one
static __device__ inline
unsigned _checkHeader(uint8_t const* hdr, uint8_t const* ref, uint16_t moduleId)
{
  using XtcData::Damage;
  constexpr auto frameOff = offsetof(JungfrauData::Header, framenum);
  constexpr auto timeOff  = offsetof(JungfrauData::Header, timestamp);
  constexpr auto modIdOff = offsetof(JungfrauData::Header, moduleID);
  unsigned bad{0};
  if (ref && _loadHalves<uint64_t>(hdr + frameOff) != _loadHalves<uint64_t>(ref + frameOff))
    bad |= damageBit(Damage::OutOfOrder);
  if (ref && _loadHalves<uint64_t>(hdr + timeOff)  != _loadHalves<uint64_t>(ref + timeOff))
    bad |= damageBit(Damage::Corrupted);
  if (_loadHalves<uint16_t>(hdr + modIdOff) != moduleId)
    bad |= damageBit(Damage::Corrupted);
  return bad;
}

// Scatter each module's packets to where their headers say, calling op.pixel(module, i,
// value, present) for every pixel and op.module(module, header) once per block, header
// being the first-arrived packet's, or null.  The nested packet offsets are computed,
// not walked serially, from the fixed packet size:
//
//   [header lw][sub-frame 0 padded to lw][tail lw][sub-frame 1 padded][tail lw]...
//
// Each packet's tail is still read, to check its size.  Returns the event's Damage bits,
// valid in thread 0.  The checks are Drp::Jungfrau::_event()'s, but where it stops placing
// packets at the first bad one, this places every packet with a valid packetnum and drops
// only wrong-sized ones; framenum isn't compared with the L1Accept count, which the device
// doesn't have.
template <class Op>
static __device__
uint16_t jungfrauScatter(const EventPayload& pyld, unsigned nModules, uint16_t const* moduleIds,
                         unsigned tid, unsigned stride, Op& op)
{
  using namespace JungfrauLayout;
  using XtcData::Damage;
  constexpr auto MissingData{damageBit(Damage::MissingData)};
  uint16_t damage{0};

  // Which input packet holds which output packet slot.  Rebuilt per module;
  // NotPresent marks a slot no packet claimed, whose pixels are zeroed.
  constexpr uint8_t NotPresent{0xff};
  __shared__ uint8_t slotToPacket[PacketNum];
  __shared__ unsigned pktDamage;        // The module's packet checks, ORed

  constexpr auto pktNumOff = offsetof(JungfrauData::Header, packetnum);

  for (unsigned module = 0; module < nModules; ++module) {
    auto const& modSub = (*pyld.subFrames)[tdestOfModule(module)];

    __syncthreads();                    // Done with the previous module's map
    for (auto slot = threadIdx.x; slot < PacketNum; slot += blockDim.x) {
      slotToPacket[slot] = NotPresent;
    }
    if (threadIdx.x == 0)  pktDamage = 0;
    __syncthreads();

    // The nested batch begins at the module sub-frame's first byte; a module that is
    // absent, or not in the expected nested layout, reads as zeros
    auto const __restrict__ nested = (EvtBatcherHeader const*)modSub.data(pyld.data);
    auto const lineWidth = modSub.size ? nested->lineWidth() : 1u;
    auto const paddedPkt = (JungfrauData::PacketSize + lineWidth - 1) & ~(lineWidth - 1);
    auto const nestedSz  = lineWidth + PacketNum * (paddedPkt + lineWidth);
    if (modSub.size == 0 || modSub.size < nestedSz) {
      if (threadIdx.x == 0) {
        op.module(module, nullptr);
        damage |= MissingData;
      }
      for (auto i = tid; i < ModulePixels; i += stride)  op.pixel(module, i, 0, false);
      continue;
    }
    auto const __restrict__ pktBase = (uint8_t const*)nested + lineWidth;
    auto const              pktPitch = paddedPkt + lineWidth;
    auto const pktOk = [&](unsigned pkt) {
      auto const __restrict__ tail =
        (EvtBatcherSubFrameTail const*)(pktBase + pkt * pktPitch + paddedPkt);
      return tail->size() == JungfrauData::PacketSize;
    };

    // Build the inverse map, one thread per packet.  The header's packetnum says where
    // the packet's pixels belong, as on the CPU side; a value outside the frame means
    // an extra packet, which is dropped.  Only block 0's damage is reported, so only it
    // checks the packets.
    auto const checker = blockIdx.x == 0;
    auto const hasRef  = pktOk(0);
    unsigned bad{0};
    for (auto pkt = threadIdx.x; pkt < PacketNum; pkt += blockDim.x) {
      if (!pktOk(pkt)) {                // Wrong size: drop
        if (checker)  bad |= damageBit(Damage::Corrupted);
        continue;
      }
      auto const hdr = pktBase + pkt * pktPitch;
      if (checker)  bad |= _checkHeader(hdr, hasRef ? pktBase : nullptr, moduleIds[module]);
      auto const pktNum = _loadHalves<uint32_t>(hdr + pktNumOff);
      if (pktNum < PacketNum)  slotToPacket[pktNum] = uint8_t(pkt);
    }
    if (bad)  atomicOr(&pktDamage, bad);
    __syncthreads();

    if (threadIdx.x == 0)  op.module(module, hasRef ? pktBase : nullptr);
    if (checker) {                      // Block-uniform, so all of block 0 reaches the barrier
      bool missing{false};
      for (auto slot = threadIdx.x; slot < PacketNum; slot += blockDim.x) {
        missing |= slotToPacket[slot] == NotPresent;
      }
      if (__syncthreads_or(missing))  damage |= MissingData;
      damage |= pktDamage;
      if (modSub.size > nestedSz)  damage |= damageBit(Damage::Truncated);  // Extra packets
    }

    // Iterating over output slots means a missing packet is zeroed as it is met, with
    // no separate clearing pass
    for (auto i = tid; i < ModulePixels; i += stride) {
      auto const slot = i / PixelPerPacket;
      auto const pix  = i - slot * PixelPerPacket;
      auto const pkt  = slotToPacket[slot];
      if (pkt == NotPresent) {          // Packet never arrived
        op.pixel(module, i, 0, false);
        continue;
      }
      auto const __restrict__ raw =
        (uint16_t const*)(pktBase + pkt * pktPitch + sizeof(JungfrauData::Header));
      op.pixel(module, i, raw[pix], true);
    }
  }
  return damage;
}

// BEAM: calibrate each pixel into the calibrated buffer
struct JungfrauCalibOp
{
  float const* peds;
  float const* gains;
  unsigned     nPixels;                 // nModules * ModulePixels, the p/g stride
  float*       out;

  __device__ void module(unsigned, uint8_t const*) {}
  __device__ void pixel(unsigned module, unsigned i, uint16_t value, bool present)
  {
    using namespace JungfrauLayout;
    auto const idx = module * ModulePixels + i;
    if (!present) {
      out[idx] = 0.f;
      return;
    }
    auto const range = (value >> RangeOffset) & ((1u << RangeBits) - 1u);
    auto const data  = value & ((1u << RangeOffset) - 1u);
    out[idx] = (float(data) - peds[range * nPixels + idx]) * gains[range * nPixels + idx];
  }
};

// CALIB and prescaled raw: one module's u16 frame and scalars into the raw block, as the
// CPU DRP records them, counting hot pixels by Drp::Jungfrau::_countNumHotPixels()'s rule
struct JungfrauRawOp
{
  JungfrauHotPixelCfg cfg;              // A copy: the original is in host memory
  uint8_t*            raw;
  unsigned            hot{0};           // This thread's hot pixels

  __device__ void module(unsigned, uint8_t const* header)
  {
    if (blockIdx.x != 0)  return;       // One block writes the frame's scalars
    using namespace JungfrauRawLayout;
    uint64_t frameCnt{0}, timestamp{0};
    if (header) {
      frameCnt  = _loadHalves<uint64_t>(header + offsetof(JungfrauData::Header, framenum));
      timestamp = _loadHalves<uint64_t>(header + offsetof(JungfrauData::Header, timestamp));
    }
    _storeBytes(raw + FrameCnt,       frameCnt);
    _storeBytes(raw + Timestamp,      timestamp);
    _storeBytes(raw + HotPixelThresh, cfg.threshold);
    _storeBytes(raw + MaxHotPixels,   cfg.maxHotPixels);
  }
  __device__ void pixel(unsigned, unsigned i, uint16_t value, bool present)
  {
    ((uint16_t*)raw)[i] = value;        // Absent packets read as zeros
    constexpr uint16_t gainBits{3 << 14};
    constexpr uint16_t dataBits{(1 << 14) - 1};
    auto const adu = value & dataBits;
    auto const over = cfg.inFixedGain ? adu > cfg.threshold : dataBits - adu > cfg.threshold;
    if (present && (value & gainBits) == gainBits && over)  ++hot;
  }

  // Sum the threads' counts; the last block to finish writes the event's total and
  // clears the counters for the next event in this pebble
  __device__ void finish(JungfrauHotPixelCtr* ctr)
  {
    __shared__ unsigned blockHot;
    __shared__ bool     isLast;
    if (threadIdx.x == 0)  blockHot = 0;
    __syncthreads();
    if (hot)  atomicAdd(&blockHot, hot);
    __syncthreads();
    if (threadIdx.x == 0) {
      atomicAdd(&ctr->count, blockHot);
      __threadfence();
      isLast = atomicInc(&ctr->blocksDone, gridDim.x - 1) == gridDim.x - 1;  // Wraps to 0
      if (isLast) {
        _storeBytes(raw + JungfrauRawLayout::NumHotPixels, atomicExch(&ctr->count, 0u));
      }
    }
  }
};

// BEAM: calibrate, and copy the raw u16 of the events the Reader gave a raw block to
struct JungfrauCalib
{
  float const*               peds;
  float const*               gains;
  unsigned                   nModules;
  unsigned                   nPixels;   // nModules * ModulePixels, the p/g stride
  uint16_t const*            moduleIds; // [nModules]
  JungfrauHotPixelCfg const* hotCfg;    // Null: no raw copy (more than one module)
  JungfrauHotPixelCtr*       hotCtrs;   // [nbuffers]

  __device__
  uint16_t process(const EventPayload& pyld, unsigned tid, unsigned stride) const
  {
    // hasData is false for a transition -- whose batch has no data sub-frames --
    // and for any payload whose size or layout the Reader did not recognise
    if (!pyld.hasData)  return 0;

    JungfrauCalibOp calib{peds, gains, nPixels, pyld.out};
    if (!pyld.raw || !hotCfg)           // Selected by pyld.raw, never keepRaw
      return jungfrauScatter(pyld, nModules, moduleIds, tid, stride, calib);
    struct Both {
      JungfrauCalibOp& calib;
      JungfrauRawOp    raw;
      __device__ void module(unsigned m, uint8_t const* h) { raw.module(m, h); }
      __device__ void pixel(unsigned m, unsigned i, uint16_t v, bool p)
      { calib.pixel(m, i, v, p);  raw.pixel(m, i, v, p); }
    } both{calib, {*hotCfg, pyld.raw}};
    auto const damage = jungfrauScatter(pyld, nModules, moduleIds, tid, stride, both);
    both.raw.finish(&hotCtrs[pyld.pebbleIdx]);
    return damage;
  }
};

// CALIB: record the module raw, with no calibration and no Reducer after.  The
// calibrated buffer is never written, so the trigger input must be data-independent.
struct JungfrauRaw
{
  uint16_t const*            moduleIds; // [1]
  JungfrauHotPixelCfg const* hotCfg;
  JungfrauHotPixelCtr*       hotCtrs;   // [nbuffers]

  __device__
  uint16_t process(const EventPayload& pyld, unsigned tid, unsigned stride) const
  {
    if (!pyld.hasData || !pyld.raw)  return 0;
    JungfrauRawOp raw{*hotCfg, pyld.raw};
    auto const damage = jungfrauScatter(pyld, 1, moduleIds, tid, stride, raw);
    raw.finish(&hotCtrs[pyld.pebbleIdx]);
    return damage;
  }
};

  } // Gpu
} // Drp
