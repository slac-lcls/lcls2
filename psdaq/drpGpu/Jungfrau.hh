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
  void event(XtcData::Dgram& dgram, const void* bufEnd, PGPEvent* event, uint64_t count) override;
  using Gpu::Detector::event;
public:
  unsigned     rangeOffset()       const override { return RangeOffset; }
  unsigned     rangeBits()         const override { return RangeBits; }
  float const* pedestals_d()       const override { return m_pedsVec_d; };
  float const* gains_d()           const override { return m_gainsVec_d; };
  // The highest tdest in use, plus one
  unsigned     subframeCount()     const override
  { return tdestOfModule(m_nModules - 1) + 1; }
  unsigned     firstDataSubframe() const override { return FirstDataTdest; }

  void recordEvent(cudaStream_t, unsigned blocks, unsigned threads,
                   const EventKernelArgs&) override;

  auto nModules() const { return m_nModules; }
  auto nPixels()  const { return m_nModules * ModulePixels; }
private:
  unsigned m_nModules;                  // From the lane mask, as on the CPU side
  float*   m_pedsVec_d;                 // [NRanges * nPixels()]
  float*   m_gainsVec_d;                // [NRanges * nPixels()]
};

  } // Gpu
} // Drp
