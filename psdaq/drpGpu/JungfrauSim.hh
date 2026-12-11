#pragma once

#include "Detector.hh"
#include "JungfrauCalib.cuh"            // The payload layout

#include "xtcdata/xtc/TransitionId.hh"
#include "drp/drp.hh"

namespace Drp {
  namespace Gpu {

// Gpu::Jungfrau's data path without the hardware: the event simulator injects batched
// payloads of shuffled packets, which JungfrauCalib reassembles and calibrates
class JungfrauSim : public Gpu::Detector
{
public:
  JungfrauSim(Parameters& para, MemPoolGpu& pool);
  virtual ~JungfrauSim() override;

public:
  unsigned configure(const std::string& config_alias, XtcData::Xtc&, const void* bufEnd) override;
  unsigned beginrun (XtcData::Xtc& xtc, const void* bufEnd, const nlohmann::json& info) override;
  void event(XtcData::Dgram& dgram, const void* bufEnd, PGPEvent* event, uint64_t count) override;
  using Gpu::Detector::event;
public:
  unsigned     rangeOffset()       const override { return JungfrauLayout::RangeOffset; }
  unsigned     rangeBits()         const override { return JungfrauLayout::RangeBits; }
  float const* pedestals_d()       const override { return m_peds_d; }
  float const* gains_d()           const override { return m_gains_d; }
  unsigned     subframeCount()     const override
  { return JungfrauLayout::subframeCount(m_nModules); }
  unsigned     firstDataSubframe() const override { return JungfrauLayout::FirstDataTdest; }

  // As Gpu::Jungfrau: one module's raw, as Drp::Jungfrau records it, and none for more
  size_t       rawSize()           const override
  { return m_nModules == 1 ? JungfrauRawLayout::Bytes : 0; }
  unsigned     rawShape(unsigned* shape) const override
  {
    shape[0] = 1;
    shape[1] = JungfrauData::Rows;
    shape[2] = JungfrauData::Cols;
    return 3;
  }
  void         rawEvent(XtcData::Xtc& xtc, const void* bufEnd) override;

  void recordEvent(cudaStream_t, unsigned blocks, unsigned threads,
                   const EventKernelArgs&) override;

  void         issuePhase2(XtcData::TransitionId::Value tid) override;
  float const* referenceBuffers() const override;
  unsigned     referenceBufCnt()  const override;

  auto nPixels() const { return m_nModules * JungfrauLayout::ModulePixels; }
private:
  unsigned m_nModules{0};               // From the lane mask, as Gpu::Jungfrau
  float*   m_peds_d{nullptr};           // [NRanges][nPixels()]
  float*   m_gains_d{nullptr};          // [NRanges][nPixels()]
  JungfrauHotPixelCfg* m_hotCfg_d{nullptr};
  JungfrauHotPixelCtr* m_hotCtrs_d{nullptr};  // [nbuffers]
  uint16_t*            m_moduleIds_d{nullptr};  // [m_nModules]
};

  } // Gpu
} // Drp
