#include "Jungfrau.hh"
#include "JungfrauConstants.hh"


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



Jungfrau::Jungfrau(Parameters& para, MemPoolGpu& pool) :
  Drp::Gpu::Detector(&para, &pool),
  m_nModules       (0),
  m_pedsVec_d      (nullptr),
  m_gainsVec_d     (nullptr),
  m_hotCfg         (nullptr),
  m_hotCtrs_d      (nullptr),
  m_moduleIds_d    (nullptr)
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

  chkError(hostAlloc(&m_hotCfg, sizeof(*m_hotCfg)));
  *m_hotCfg = {};
  chkError(cudaMalloc(&m_hotCtrs_d,    pool.nbuffers() * sizeof(*m_hotCtrs_d)));
  chkError(cudaMemset( m_hotCtrs_d, 0, pool.nbuffers() * sizeof(*m_hotCtrs_d)));
  chkError(cudaMalloc(&m_moduleIds_d,    m_nModules * sizeof(*m_moduleIds_d)));
  chkError(cudaMemset( m_moduleIds_d, 0, m_nModules * sizeof(*m_moduleIds_d)));
}

Jungfrau::~Jungfrau()
{
  auto pool = m_pool->getAs<MemPoolGpu>();
  if (m_moduleIds_d) chkError(cudaFree(m_moduleIds_d));
  if (m_hotCtrs_d)   chkError(cudaFree(m_hotCtrs_d));
  if (m_hotCfg)      chkError(hostFree(m_hotCfg));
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

  // The raw block holds one module, described by module 0's Names
  auto const prescaling = m_pool->getAs<MemPoolGpu>()->prescaleBufCnt() != 0;
  if ((m_passthru || prescaling) && m_nModules > 1) {
    m_error = std::string(m_passthru ? "CALIB" : "prescaling") +
              " supports one module, not " + std::to_string(m_nModules);
    logging::error("Gpu::Jungfrau: %s", m_error.c_str());
    return 1;
  }

  // Adopt the Names Drp::Jungfrau already declared under this NamesId: psana rejects a
  // second declaration as a duplicate namesId.  The copy is deep.
  NamesId namesId(nodeId, EventNamesIndex);
  auto& baseLookup = m_det->namesLookup();
  if (baseLookup.find(namesId) == baseLookup.end()) {
    logging::error("Gpu::Jungfrau::configure: Drp::Jungfrau declared no Names "
                   "for namesId 0x%x", unsigned(namesId));
    return 1;
  }
  m_namesLookup[namesId] = baseLookup[namesId];

  _updateHotPixelCfg();

  // Drp::Jungfrau learned the module IDs from the SLS detector at Connect
  auto const& jungfrau = *static_cast<Drp::Jungfrau*>(m_det);
  std::vector<uint16_t> moduleIds(m_nModules);
  for (unsigned i = 0; i < m_nModules; ++i)  moduleIds[i] = jungfrau.moduleId(i);
  chkError(cudaMemcpy(m_moduleIds_d, moduleIds.data(), moduleIds.size() * sizeof(*m_moduleIds_d),
                      cudaMemcpyDefault));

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

  // Pass-through records raw, so a CALIB run can take darks for modules without constants
  if (m_passthru)  return rc;

  auto const& jungfrau = *static_cast<Drp::Jungfrau*>(m_det);
  auto const& serNos   = jungfrau.serNos();
  auto        segNos   = jungfrau.segNos();
  if (segNos.empty())  segNos.push_back(m_para->detSegment);
  auto const  calibDet = m_para->kwargs.find("calibDet");
  std::vector<float> peds (NRanges * nPixels(), 0.0);
  std::vector<float> gains(NRanges * nPixels(), 0.0);
  if (serNos.size() != m_nModules || segNos.size() != m_nModules) {
    logging::error("Gpu::Jungfrau: %zu serial and %zu segment numbers for %u module(s)",
                   serNos.size(), segNos.size(), m_nModules);
    rc = 1;
  } else {
    auto const det = calibDet != m_para->kwargs.end() ? calibDet->second : std::string();
    if (fetchJungfrauConstants("pedestals", serNos, segNos, det, runInfo, peds, m_warnings))
      rc = 1;
    if (fetchJungfrauConstants("gain_factors", serNos, segNos, det, runInfo, gains, m_warnings))
      rc = 1;
  }
  if (rc)  m_error = "failed to fetch calibration constants";
  chkError(cudaMemcpy(m_pedsVec_d,  peds.data(),  peds.size()  * sizeof(*m_pedsVec_d),  cudaMemcpyDefault));
  chkError(cudaMemcpy(m_gainsVec_d, gains.data(), gains.size() * sizeof(*m_gainsVec_d), cudaMemcpyDefault));

  return rc;
}

unsigned Jungfrau::stepScan(const json& stepInfo, Xtc& xtc, const void* bufEnd)
{
  auto rc = Gpu::Detector::stepScan(stepInfo, xtc, bufEnd);
  _updateHotPixelCfg();                 // A step may change the gain mode
  return rc;
}

void Jungfrau::_updateHotPixelCfg()
{
  auto const& jungfrau = *static_cast<Drp::Jungfrau*>(m_det);
  *m_hotCfg = {jungfrau.hotPixelThreshold(), jungfrau.maxHotPixels(), jungfrau.inFixedGain(0)};
}

void Jungfrau::rawEvent(Xtc& xtc, const void* bufEnd)
{
  describeJungfrauRaw(xtc, bufEnd, namesLookup(), NamesId(nodeId, EventNamesIndex));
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
  if (m_passthru) {
    _event<JungfrauRaw><<<blocks, threads, 0, stream>>>(args, JungfrauRaw{m_moduleIds_d, m_hotCfg, m_hotCtrs_d});
    return;
  }
  // Prescaled raw rides along with the calibration, for one module only
  auto const hotCfg = m_nModules == 1 ? m_hotCfg : nullptr;
  JungfrauCalib const calib{m_pedsVec_d, m_gainsVec_d, m_nModules, nPixels(), m_moduleIds_d,
                            hotCfg, m_hotCtrs_d};
  _event<JungfrauCalib><<<blocks, threads, 0, stream>>>(args, calib);
}

// The class factory

extern "C" Drp::Gpu::Detector* createDetector(Drp::Parameters& para, Drp::Gpu::MemPoolGpu& pool)
{
  return new Jungfrau(para, pool);
}
