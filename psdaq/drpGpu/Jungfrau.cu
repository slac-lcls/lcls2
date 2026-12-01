#include "Jungfrau.hh"


#include "psdaq/service/EbDgram.hh"
#include "xtcdata/xtc/VarDef.hh"
#include "xtcdata/xtc/DescData.hh"
#include "psalg/utils/SysLog.hh"


using logging = psalg::SysLog;
using namespace XtcData;
using namespace Pds;
using namespace Drp::Gpu;
using json = nlohmann::json;

struct jf_domain{ static constexpr char const* name{"Jungfrau"}; };
using jf_scoped_range = nvtx3::scoped_range_in<jf_domain>;


namespace Drp {
  class PGPEvent;
  namespace Gpu {

class RawDef : public VarDef
{
public:
  enum index
    {
      raw
    };

  RawDef()
  {
    Alg raw("raw", 0, 0, 0);
    NameVec.push_back({"raw", Name::UINT8, 1});
  }
};
  } // Gpu
} // Drp

Jungfrau::Jungfrau(Parameters& para, MemPoolGpu& pool) :
  Drp::Gpu::Detector(&para, &pool),
  m_nModules       (0),
  m_pedsVec_d      (nullptr),
  m_gainsVec_d     (nullptr)
{
  // Count modules the same way Drp::Jungfrau's constructor does, so that the two
  // agree about which lane is which module
  for (size_t i = 0; i < PGP_MAX_LANES - 1; ++i) {
    if (para.laneMask & (1 << i))  ++m_nModules;
  }
  if (m_nModules == 0) {
    logging::critical("Jungfrau needs at least one lane in the lane mask (0x%x)", para.laneMask);
    abort();
  }

  // This timebase adds a further batcher layer, which the Reader's scan can't handle
  // @todo: Support this if the GPU firmware can produce it
  auto tb = para.kwargs.find("timebase");
  if ((tb != para.kwargs.end()) && (tb->second == std::string("119M"))) {
    logging::critical("Gpu::Jungfrau does not support the 119M timebase, which "
                      "adds an outer AxiStream Batcher layer");
    abort();
  }

  // Use the CPU-side Drp::Jungfrau for panel setup, configuration and the
  // Python- and SLS-driven bits
  _initialize<Drp::Jungfrau>(para, pool);

  logging::info("Gpu::Jungfrau: %u module(s), %u pixels", m_nModules, nPixels());

  // Check the DMA buffers fit the payload plus, for each of the two batcher levels, a
  // header line and a padded tail line per sub-frame
  constexpr size_t maxLineWidth{64};    // Widest AXI stream this can arrive on
  size_t const outerSubFrames{subframeCount()};
  size_t const innerSubFrames{size_t(m_nModules) * PacketNum};
  size_t const batchOverhead{(1 + outerSubFrames + m_nModules + innerSubFrames) * maxLineWidth};
  size_t const minDmaSize{size_t(m_nModules) * PacketNum * Drp::JungfrauData::PacketSize +
                          sizeof(TimingHeader) + batchOverhead};
  if (minDmaSize > pool.dmaSize()) {
    logging::critical("DMA buffer of %zu bytes is too small for %u module(s) of "
                      "%u packets: need %zu",
                      pool.dmaSize(), m_nModules, PacketNum, minDmaSize);
    abort();
  }

  // Set up buffers
  pool.createCalibBuffers(nPixels());

  // Allocate space for the calibration constants
  chkError(cudaMalloc(&m_pedsVec_d,  NRanges * nPixels() * sizeof(*m_pedsVec_d)));
  chkError(cudaMalloc(&m_gainsVec_d, NRanges * nPixels() * sizeof(*m_gainsVec_d)));
}

Jungfrau::~Jungfrau()
{
  auto pool = m_pool->getAs<MemPoolGpu>();
  if (m_gainsVec_d)  chkError(cudaFree(m_gainsVec_d));
  if (m_pedsVec_d)   chkError(cudaFree(m_pedsVec_d));

  pool->destroyCalibBuffers();
}

unsigned Jungfrau::configure(const std::string& config_alias, Xtc& xtc, const void* bufEnd)
{
  logging::info("Gpu::Jungfrau configure");

  // Configure the CPU-side detector for the modules
  unsigned rc = m_det->configure(config_alias, xtc, bufEnd);
  if (rc) {
    logging::error("Gpu::Jungfrau::configure failed for %s\n", m_para->device);
    return rc;
  }

  Alg alg("raw", 0, 0, 0);
  NamesId namesId(nodeId, EventNamesIndex);
  Names& names = *new(xtc, bufEnd) Names(bufEnd,
                                         m_para->detName.c_str(), alg,
                                         m_para->detType.c_str(), m_para->serNo.c_str(), namesId, m_para->detSegment);
  RawDef dataDef;
  names.add(xtc, bufEnd, dataDef);
  m_namesLookup[namesId] = NameIndex(names);

  logging::info("Gpu::Jungfrau configure: xtc size %u", xtc.sizeofPayload());

  return 0;
}

unsigned Jungfrau::beginrun(Xtc& xtc, const void* bufEnd, const json& runInfo)
{
  unsigned rc = m_det->beginrun(xtc, bufEnd, runInfo);
  if (rc) {
    logging::error("Gpu::Jungfrau::beginrun failed for %s\n", m_para->device);
    return rc;
  }

  // Load the calibration constants onto the GPU
  // @todo: Fetch calibration constants.  The CPU-side Jungfrau writes raw data
  //        and leaves calibration to analysis, so there is no source for these
  //        yet; a unit pedestal and gain make the conversion a pass-through.
  auto const nPix = nPixels();
  std::vector<float> peds(nPix, 0.0);
  std::vector<float> gains(nPix, 1.0);
  auto peds_d  = m_pedsVec_d;
  auto gains_d = m_gainsVec_d;
  for (unsigned range = 0; range < NRanges; ++range) {
    chkError(cudaMemcpy(peds_d,  peds.data(),  nPix * sizeof(*peds_d),  cudaMemcpyDefault));
    chkError(cudaMemcpy(gains_d, gains.data(), nPix * sizeof(*gains_d), cudaMemcpyDefault));
    peds_d  += nPix;
    gains_d += nPix;
  }

  return rc;
}

void Jungfrau::event(Dgram& dgram, const void* bufEnd, PGPEvent* event, uint64_t count)
{
  constexpr uint32_t lane{0}; // The lane is always 0 for GPU-enabled PGP devices
  DmaBuffer* buffer = &event->buffers[lane];
  size_t size = buffer->size;

  auto const minEventSize{sizeof(TimingHeader) +
                          size_t(m_nModules) * PacketNum * Drp::JungfrauData::PacketSize};
  if      (size  < minEventSize)       dgram.xtc.damage.increase(Damage::MissingData);
  else if (size == m_pool->dmaSize())  dgram.xtc.damage.increase(Damage::Truncated);

  // @todo: Deal with prescaled raw for the modules here?
}

// Instantiating the kernel template here puts the interpretation in the same CUDA
// module as the kernel, so it inlines.  See ReaderKernels.cuh.
void Jungfrau::recordEvent(cudaStream_t           stream,
                           unsigned               blocks,
                           unsigned               threads,
                           const EventKernelArgs& args)
{
  JungfrauCalib const calib{m_pedsVec_d, m_gainsVec_d, m_nModules, nPixels()};
  _event<JungfrauCalib><<<blocks, threads, 0, stream>>>(args, calib);
}

// The class factory

extern "C" Drp::Gpu::Detector* createDetector(Drp::Parameters& para, Drp::Gpu::MemPoolGpu& pool)
{
  return new Jungfrau(para, pool);
}
