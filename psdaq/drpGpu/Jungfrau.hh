#pragma once

#include "Detector.hh"

#include "drp/Jungfrau.hh"              // CPU-side Detector implementation
#include "drp/drp.hh"
#include "JungfrauCalib.cuh"            // The payload layout

namespace Drp {
  namespace Gpu {

class Jungfrau : public Gpu::Detector
{
public:
  Jungfrau(Parameters& para, MemPoolGpu& pool);
  virtual ~Jungfrau() override;

public:  // Jungfrau parameters; see JungfrauLayout
  static const unsigned ModulePixels   { JungfrauLayout::ModulePixels };
  static const unsigned PacketNum      { JungfrauLayout::PacketNum };
  static const unsigned RangeOffset    { JungfrauLayout::RangeOffset };
  static const unsigned RangeBits      { JungfrauLayout::RangeBits };
  static const unsigned NRanges        { JungfrauLayout::NRanges };
  static const unsigned FirstDataTdest { JungfrauLayout::FirstDataTdest };

  hostFunc deviceFunc
  static unsigned tdestOfModule(unsigned module)
  { return JungfrauLayout::tdestOfModule(module); }

public:
  unsigned configure(const std::string& config_alias, XtcData::Xtc&, const void* bufEnd) override;
  unsigned beginrun(XtcData::Xtc& xtc, const void* bufEnd, const nlohmann::json& runInfo) override;
  unsigned stepScan(const nlohmann::json& stepInfo, XtcData::Xtc& xtc, const void* bufEnd) override;
  void event(XtcData::Dgram& dgram, const void* bufEnd, PGPEvent* event, uint64_t count) override;
  using Gpu::Detector::event;
public:
  unsigned     rangeOffset()       const override { return RangeOffset; }
  unsigned     rangeBits()         const override { return RangeBits; }
  float const* pedestals_d()       const override { return m_pedsVec_d; };
  float const* gains_d()           const override { return m_gainsVec_d; };
  unsigned     subframeCount()     const override
  { return JungfrauLayout::subframeCount(m_nModules); }
  unsigned     firstDataSubframe() const override { return FirstDataTdest; }

  // One module's raw as Drp::Jungfrau records it.  The recorder can't describe more, so
  // several modules have no raw block: BEAM records calibrated data only, CALIB is refused.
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

  auto nModules() const { return m_nModules; }
  auto nPixels()  const { return m_nModules * ModulePixels; }
private:
  void _updateHotPixelCfg();
private:
  unsigned             m_nModules;      // From the lane mask, as on the CPU side
  float*               m_pedsVec_d;     // [NRanges * nPixels()]
  float*               m_gainsVec_d;    // [NRanges * nPixels()]
  JungfrauHotPixelCfg* m_hotCfg_d;      // The graph, recorded before Configure, holds the pointer
  JungfrauHotPixelCtr* m_hotCtrs_d;     // [nbuffers], for the raw policies
  uint16_t*            m_moduleIds_d;   // [m_nModules], each packet's expected moduleID
};

  } // Gpu
} // Drp
