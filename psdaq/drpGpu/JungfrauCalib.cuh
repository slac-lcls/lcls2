#pragma once

// The Jungfrau's payload layout and the per-element policy that reassembles and
// calibrates it, shared by Gpu::Jungfrau and its simulator

#include "ReaderKernels.cuh"
#include "gpuUtils.hh"

#include "drp/JungfrauData.hh"          // Wire format: packets, headers, geometry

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

// Scatter each module's packets to where their headers say, and calibrate.  The
// nested packet offsets are computed, not walked serially, from the fixed packet size:
//
//   [header lw][sub-frame 0 padded to lw][tail lw][sub-frame 1 padded][tail lw]...
//
// Each packet's tail is still read, to check its size.
struct JungfrauCalib
{
  float const* peds;
  float const* gains;
  unsigned     nModules;
  unsigned     nPixels;                 // nModules * ModulePixels, the p/g stride

  __device__
  void process(const EventPayload& pyld, unsigned tid, unsigned stride) const
  {
    using namespace JungfrauLayout;

    // hasData is false for a transition -- whose batch has no data sub-frames --
    // and for any payload whose size or layout the Reader did not recognise
    if (!pyld.hasData)  return;

    // Which input packet holds which output packet slot.  Rebuilt per module;
    // NotPresent marks a slot no packet claimed, whose pixels are zeroed.
    constexpr uint8_t NotPresent{0xff};
    __shared__ uint8_t slotToPacket[PacketNum];

    constexpr auto pktNumOff = offsetof(JungfrauData::Header, packetnum);

    for (unsigned module = 0; module < nModules; ++module) {
      auto const& modSub = (*pyld.subFrames)[tdestOfModule(module)];

      __syncthreads();                  // Done with the previous module's map
      for (auto slot = threadIdx.x; slot < PacketNum; slot += blockDim.x) {
        slotToPacket[slot] = NotPresent;
      }
      __syncthreads();

      auto const __restrict__ outMod = &pyld.out[module * ModulePixels];

      if (modSub.size == 0) {           // Module absent: zero its whole frame
        for (auto i = tid; i < ModulePixels; i += stride)  outMod[i] = 0.f;
        continue;
      }

      // The nested batch begins at the module sub-frame's first byte
      auto const __restrict__ nested = (EvtBatcherHeader const*)modSub.data(pyld.data);
      auto const lineWidth = nested->lineWidth();
      auto const paddedPkt = (JungfrauData::PacketSize + lineWidth - 1) & ~(lineWidth - 1);
      auto const nestedSz  = lineWidth + PacketNum * (paddedPkt + lineWidth);
      if (modSub.size < nestedSz) {     // Not the expected nested layout
        for (auto i = tid; i < ModulePixels; i += stride)  outMod[i] = 0.f;
        continue;
      }
      auto const __restrict__ pktBase = (uint8_t const*)nested + lineWidth;
      auto const              pktPitch = paddedPkt + lineWidth;

      // Build the inverse map, one thread per packet.  The header's packetnum
      // says where the packet's pixels belong, as on the CPU side; a value
      // outside the frame means an extra packet, which is dropped.
      for (auto pkt = threadIdx.x; pkt < PacketNum; pkt += blockDim.x) {
        auto const __restrict__ tail =
          (EvtBatcherSubFrameTail const*)(pktBase + pkt * pktPitch + paddedPkt);
        if (tail->size() != JungfrauData::PacketSize)  continue;  // Wrong size: drop
        // packetnum is a uint32 in a 2-byte-packed header, so read it as two
        // uint16s to stay aligned whatever the line width
        auto const __restrict__ halves = (uint16_t const*)(pktBase + pkt * pktPitch + pktNumOff);
        auto const pktNum = unsigned(halves[0]) | (unsigned(halves[1]) << 16);
        if (pktNum < PacketNum)  slotToPacket[pktNum] = uint8_t(pkt);
      }
      __syncthreads();

      // Scatter and calibrate.  Iterating over output slots means a missing
      // packet is zeroed as it is met, with no separate clearing pass.
      auto const rangeMask{(1u << RangeBits) - 1u};
      auto const dataMask {(1u << RangeOffset) - 1u};
      for (auto i = tid; i < ModulePixels; i += stride) {
        auto const slot = i / PixelPerPacket;
        auto const pix  = i - slot * PixelPerPacket;
        auto const pkt  = slotToPacket[slot];
        if (pkt == NotPresent) {        // Packet never arrived
          outMod[i] = 0.f;
          continue;
        }
        auto const __restrict__ raw =
          (uint16_t const*)(pktBase + pkt * pktPitch + sizeof(JungfrauData::Header));
        auto const value = raw[pix];
        auto const range = (value >> RangeOffset) & rangeMask;
        auto const data  = value & dataMask;
        auto const idx   = module * ModulePixels + i;
        outMod[i] = (float(data) - peds[range * nPixels + idx]) * gains[range * nPixels + idx];
      }
    }
  }
};

  } // Gpu
} // Drp
