#include "JungfrauSim.hh"
#include "SimDetector.hh"
#include "JungfrauConstants.hh"

#include "psdaq/service/EbDgram.hh"
#include "xtcdata/xtc/VarDef.hh"
#include "xtcdata/xtc/DescData.hh"
#include "psalg/utils/SysLog.hh"

#include <algorithm>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>
#include <random>
#include <sstream>
#include <vector>

using logging = psalg::SysLog;
using namespace XtcData;
using namespace Pds;
using namespace Drp::Gpu;
using json = nlohmann::json;

namespace Drp {
  class PGPEvent;
  namespace Gpu {

// Both batcher levels use 64 B lines (2 << 5), the widest the Jungfrau's data arrives on
static constexpr unsigned LineWidthCode{5};
static constexpr size_t   LineWidth{2u << LineWidthCode};

static size_t _padded(size_t size) { return (size + LineWidth - 1) & ~(LineWidth - 1); }

// A batch begins with its header, alone on the first line
static void _beginBatch(std::vector<uint8_t>& batch)
{
  batch.assign(LineWidth, 0);
  batch[0] = EvtBatcherHeader::VERSION | (LineWidthCode << 4);  // version:4, width:4
}

// A sub-frame is its data padded to a line, then its tail on a line of its own
static void _addSubFrame(std::vector<uint8_t>& batch, unsigned tdest,
                         const uint8_t* data, size_t size)
{
  auto const pos = batch.size();
  batch.resize(pos + _padded(size) + LineWidth, 0);
  if (data)  memcpy(&batch[pos], data, size);
  auto const tail = &batch[pos + _padded(size)];
  uint32_t const tailSize = size;
  memcpy(tail, &tailSize, sizeof(tailSize));  // size, tdest, tuser first/last, width
  tail[4] = tdest;
  tail[7] = LineWidthCode;
}

// Stands in for the CPU-side Drp::Jungfrau, and generates the events
class JungfrauSimDet : public SimDetector
{
public:
  JungfrauSimDet(Parameters* para, MemPoolGpu* pool) : SimDetector(para, pool) {}
  using SimDetector::event;
  void event(Dgram&, const void* bufEnd, PGPEvent*, uint64_t count) override { /* Not used */ }

  unsigned     rangeOffset() const override { return 0; /* Not used */ }
  unsigned     rangeBits()   const override { return 0; /* Not used */ }
  float const* pedestals_d() const override { return nullptr; /* Not used */ }
  float const* gains_d()     const override { return nullptr; /* Not used */ }

  // This class only stands in for the panel; JungfrauSim launches the event kernel
  void recordEvent(cudaStream_t, unsigned, unsigned,
                   const EventKernelArgs&) override { /* Not used */ }

  // Each event's packets arrive shuffled.  With badPktPeriod, every that many'th event's
  // last-arrived packet (first-arrived if faultFirst) carries the fault, in every module.
  enum class Fault { PacketNum, Size, FrameNum, Timestamp, Extra, ModuleId };

  void generateEvents(unsigned nEvents, unsigned nModules, unsigned badPktPeriod, Fault fault,
                      bool faultFirst)
  {
    using namespace JungfrauLayout;
    m_nModules = nModules;
    auto const nPixels = nModules * ModulePixels;
    m_raw.resize(size_t(nEvents) * nPixels);
    m_present.assign(size_t(nEvents) * nModules * PacketNum, 1);

    // Gain bits 00, 01 and 11 select stages 0-2; 10 is invalid, so make it rare
    std::mt19937 rng(1);
    uint64_t nGain[NRanges]{};
    for (auto& pixel : m_raw) {
      auto const pick  = rng() % 16;
      auto const range = pick < 7 ? 0u : pick < 11 ? 1u : pick < 15 ? 3u : 2u;
      pixel = uint16_t((range << RangeOffset) | (rng() & ((1u << RangeOffset) - 1)));
      ++nGain[range];
    }
    logging::info("JungfrauSim: pixels with gain bits 00 %lu, 01 %lu, 10 %lu, 11 %lu",
                  nGain[0], nGain[1], nGain[2], nGain[3]);

    std::vector<std::vector<uint8_t>> batches(nEvents);
    std::vector<uint8_t> nested;
    std::vector<uint8_t> packet(JungfrauData::PacketSize);
    auto& header = *reinterpret_cast<JungfrauData::Header*>(packet.data());
    std::vector<unsigned> order(PacketNum);
    for (unsigned evt = 0; evt < nEvents; ++evt) {
      auto& batch = batches[evt];
      auto const badEvt = badPktPeriod && (evt % badPktPeriod == badPktPeriod - 1);
      _beginBatch(batch);
      _addSubFrame(batch, 0, nullptr, sizeof(TimingHeader));  // Filled per DMA
      for (unsigned module = 0; module < nModules; ++module) {
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        _beginBatch(nested);
        for (unsigned pkt = 0; pkt < PacketNum; ++pkt) {
          auto const slot = order[pkt];
          memset(packet.data(), 0, sizeof(header));
          header.framenum  = evt + 1;
          header.timestamp = evt;
          header.moduleID  = module;
          header.packetnum = slot;
          auto size = packet.size();
          auto const bad = badEvt && (pkt == (faultFirst ? 0 : PacketNum - 1));
          if (bad) {
            switch (fault) {
              case Fault::PacketNum: header.packetnum = PacketNum + slot;  break;
              case Fault::Size:      size -= sizeof(uint16_t);             break;  // Same padded pitch
              case Fault::FrameNum:  ++header.framenum;                    break;
              case Fault::Timestamp: ++header.timestamp;                   break;
              case Fault::ModuleId:  ++header.moduleID;                    break;
              case Fault::Extra:                                           break;
            }
            // The GPU drops a packet it can't place, so its slot reads as zeros
            if (fault == Fault::PacketNum || fault == Fault::Size)
              m_present[(size_t(evt) * nModules + module) * PacketNum + slot] = 0;
          }
          auto const pixels = &m_raw[size_t(evt) * nPixels + module * ModulePixels + slot * PixelPerPacket];
          memcpy(packet.data() + sizeof(header), pixels, PixelPerPacket * sizeof(*pixels));
          _addSubFrame(nested, 0, packet.data(), size);
          if (bad && fault == Fault::Extra)  _addSubFrame(nested, 0, packet.data(), size);  // A duplicate
        }
        // A leading duplicate pushes the last-arrived packet past the PacketNum the GPU reads
        if (badEvt && fault == Fault::Extra && faultFirst)
          m_present[(size_t(evt) * nModules + module) * PacketNum + order[PacketNum - 1]] = 0;
        _addSubFrame(batch, tdestOfModule(module), nested.data(), nested.size());
        if (module == 0)                // The firmware's timing message; its size is a stand-in
          _addSubFrame(batch, TimingMsgTdest, nullptr, 32);
      }
    }

    // SimDetector holds events at one stride; each is sent at its own size
    m_l1Bytes = 0;
    for (auto const& batch : batches)  m_l1Bytes = std::max(m_l1Bytes, batch.size());
    std::vector<uint8_t> events;
    m_sizes.clear();
    for (auto& batch : batches) {
      m_sizes.push_back(batch.size());
      batch.resize(m_l1Bytes, 0);
      events.insert(events.end(), batch.begin(), batch.end());
    }
    _loadEvents(nEvents, events, nPixels);
  }

  // The result JungfrauCalib must produce, from constants laid out [NRanges][nPixels]
  void calculateReference(const std::vector<float>& peds, const std::vector<float>& gains)
  {
    using namespace JungfrauLayout;
    auto const nPixels = m_nModules * ModulePixels;
    std::vector<float> reference(m_raw.size());
    for (unsigned evt = 0; evt < referenceBufCnt(); ++evt) {
      for (unsigned idx = 0; idx < nPixels; ++idx) {
        auto const module = idx / ModulePixels;
        auto const slot   = (idx % ModulePixels) / PixelPerPacket;
        auto const elem   = size_t(evt) * nPixels + idx;
        if (!m_present[(size_t(evt) * m_nModules + module) * PacketNum + slot]) {
          reference[elem] = 0.f;
          continue;
        }
        auto const value = m_raw[elem];
        auto const range = value >> RangeOffset;
        auto const data  = value & ((1u << RangeOffset) - 1);
        reference[elem] = (float(data) - peds[range * nPixels + idx]) * gains[range * nPixels + idx];
      }
    }
    _loadReference(reference);
  }

  size_t l1Bytes() const { return m_l1Bytes; }
protected:
  // Always written, verifying or not: without the batch the Reader can't find the
  // TimingHeader, which is sub-frame 0
  size_t _genDma(uint8_t* payload_d, const uint8_t* th, size_t thSize,
                 TransitionId::Value tid, uint32_t evtIdx, bool verify) override
  {
    if (tid == TransitionId::L1Accept) {
      uint8_t* data_d;
      auto const size = _genL1Payload(&data_d, evtIdx, m_sizes[evtIdx % m_sizes.size()]);
      chkError(cudaMemcpyAsync(payload_d, data_d, size, cudaMemcpyDefault, m_stream));
      chkError(cudaMemcpyAsync(payload_d + LineWidth, th, thSize, cudaMemcpyDefault, m_stream));
      return size;
    }
    _beginBatch(m_trBatch);             // A transition is its TimingHeader alone
    _addSubFrame(m_trBatch, 0, th, thSize);
    chkError(cudaMemcpyAsync(payload_d, m_trBatch.data(), m_trBatch.size(), cudaMemcpyDefault, m_stream));
    return m_trBatch.size();
  }
private:
  unsigned              m_nModules{0};
  size_t                m_l1Bytes{0};    // The largest event
  std::vector<size_t>   m_sizes;        // [nEvents]
  std::vector<uint16_t> m_raw;          // [nEvents][nPixels], each pixel where it belongs
  std::vector<uint8_t>  m_present;      // [nEvents][nModules][PacketNum]
  std::vector<uint8_t>  m_trBatch;
};

  } // Gpu
} // Drp


JungfrauSim::JungfrauSim(Parameters& para, MemPoolGpu& pool) :
  Gpu::Detector(&para, &pool)
{
  for (size_t i = 0; i < PGP_MAX_LANES - 1; ++i) {
    if (para.laneMask & (1 << i))  ++m_nModules;
  }
  if (m_nModules == 0) {
    logging::critical("JungfrauSim needs at least one lane in the lane mask (0x%x)", para.laneMask);
    abort();
  }

  _initialize<JungfrauSimDet>(para, pool);

  auto& simDet = *static_cast<JungfrauSimDet*>(m_det);
  constexpr unsigned nEvents{16};
  unsigned long badPktPeriod{0};
  auto const badPkt = para.kwargs.find("sim_bad_packet");
  if (badPkt != para.kwargs.end()) {
    auto const& value = badPkt->second;
    size_t pos{0};
    try { badPktPeriod = std::stoul(value, &pos); }
    catch (const std::logic_error&) { pos = 0; }  // invalid_argument, out_of_range
    if (pos == 0 || pos != value.size() || value[0] == '-') {
      logging::critical("sim_bad_packet=%s: expected an event period, 0 for none", value.c_str());
      abort();
    }
    // The pre-generated events replay in a cycle, so only a divisor of it gives 1 in N
    if (badPktPeriod && nEvents % badPktPeriod) {
      logging::critical("sim_bad_packet=%s: expected 0 or a divisor of %u", value.c_str(), nEvents);
      abort();
    }
  }
  using Fault = JungfrauSimDet::Fault;
  static const std::map<std::string, Fault> faults{
    {"packetnum", Fault::PacketNum}, {"size",  Fault::Size},  {"framenum", Fault::FrameNum},
    {"timestamp", Fault::Timestamp}, {"extra", Fault::Extra}, {"moduleid", Fault::ModuleId}};
  auto fault = Fault::PacketNum;
  auto const pktFault = para.kwargs.find("sim_packet_fault");
  if (pktFault != para.kwargs.end()) {
    auto const it = faults.find(pktFault->second);
    if (it == faults.end()) {
      logging::critical("sim_packet_fault=%s: expected packetnum, size, framenum, timestamp, "
                        "extra or moduleid", pktFault->second.c_str());
      abort();
    }
    fault = it->second;
  }
  // The first-arrived packet is the GPU's reference for the others' headers
  bool faultFirst{false};
  auto const faultPkt = para.kwargs.find("sim_fault_first");
  if (faultPkt != para.kwargs.end()) {
    if (faultPkt->second != "0" && faultPkt->second != "1") {
      logging::critical("sim_fault_first=%s: expected 0 or 1", faultPkt->second.c_str());
      abort();
    }
    faultFirst = faultPkt->second == "1";
  }
  // Without a period no event is faulted, so a run would look like a clean fault test
  if (!badPktPeriod && (pktFault != para.kwargs.end() || faultPkt != para.kwargs.end())) {
    logging::critical("sim_packet_fault and sim_fault_first need sim_bad_packet=N");
    abort();
  }
  simDet.generateEvents(nEvents, m_nModules, badPktPeriod, fault, faultFirst);
  if (simDet.l1Bytes() + sizeof(DmaDsc) > pool.dmaSize()) {
    logging::critical("DMA buffer of %zu bytes is too small for %u module(s): need %zu",
                      pool.dmaSize(), m_nModules, simDet.l1Bytes() + sizeof(DmaDsc));
    abort();
  }
  logging::info("JungfrauSim: %u module(s), %u pixels, %zu B per event",
                m_nModules, nPixels(), simDet.l1Bytes());

  pool.createCalibBuffers(nPixels());

  auto const nRanges = JungfrauLayout::NRanges;
  chkError(cudaMalloc(&m_peds_d,  nRanges * nPixels() * sizeof(*m_peds_d)));
  chkError(cudaMalloc(&m_gains_d, nRanges * nPixels() * sizeof(*m_gains_d)));

  // Drp::Jungfrau's defaults, in dynamic gain
  chkError(hostAlloc(&m_hotCfg, sizeof(*m_hotCfg)));
  *m_hotCfg = {15000, 3400, false};
  chkError(cudaMalloc(&m_hotCtrs_d,    pool.nbuffers() * sizeof(*m_hotCtrs_d)));
  chkError(cudaMemset( m_hotCtrs_d, 0, pool.nbuffers() * sizeof(*m_hotCtrs_d)));

  // The generated headers' moduleID is the module's index
  std::vector<uint16_t> moduleIds(m_nModules);
  std::iota(moduleIds.begin(), moduleIds.end(), 0);
  chkError(cudaMalloc(&m_moduleIds_d, moduleIds.size() * sizeof(*m_moduleIds_d)));
  chkError(cudaMemcpy( m_moduleIds_d, moduleIds.data(), moduleIds.size() * sizeof(*m_moduleIds_d),
                       cudaMemcpyDefault));
}

JungfrauSim::~JungfrauSim()
{
  auto pool = m_pool->getAs<MemPoolGpu>();
  if (m_moduleIds_d)  chkError(cudaFree(m_moduleIds_d));
  if (m_hotCtrs_d)  chkError(cudaFree(m_hotCtrs_d));
  if (m_hotCfg)     chkError(hostFree(m_hotCfg));
  if (m_gains_d)  chkError(cudaFree(m_gains_d));
  if (m_peds_d)   chkError(cudaFree(m_peds_d));
  pool->destroyCalibBuffers();
}

unsigned JungfrauSim::configure(const std::string& config_alias, Xtc& xtc, const void* bufEnd)
{
  unsigned rc = m_det->configure(config_alias, xtc, bufEnd);
  if (rc) {
    logging::error("Gpu::JungfrauSim::configure failed for %s\n", m_para->device);
    return rc;
  }

  auto const prescaling = m_pool->getAs<MemPoolGpu>()->prescaleBufCnt() != 0;
  if ((m_passthru || prescaling) && m_nModules > 1) {
    m_error = std::string(m_passthru ? "CALIB" : "prescaling") +
              " supports one module, not " + std::to_string(m_nModules);
    logging::error("Gpu::JungfrauSim: %s", m_error.c_str());
    return 1;
  }

  // As Drp::Jungfrau declares module 0, so psana reads the files as a jungfrau's; the
  // serial is calibSerNo's, if given, so psana finds the same constants
  auto const calibSerNo = m_para->kwargs.find("calibSerNo");
  auto const serNo = calibSerNo != m_para->kwargs.end()
                   ? calibSerNo->second.substr(0, calibSerNo->second.find('_'))
                   : std::string("sim");
  Alg alg("raw", 0, 2, 0);
  NamesId namesId(nodeId, EventNamesIndex);
  Names& names = *new(xtc, bufEnd) Names(bufEnd,
                                         m_para->detName.c_str(), alg,
                                         "jungfrau", serNo.c_str(), namesId, m_para->detSegment);
  JungfrauDef dataDef;
  names.add(xtc, bufEnd, dataDef);
  m_namesLookup[namesId] = NameIndex(names);

  return rc;
}

unsigned JungfrauSim::beginrun(Xtc& xtc, const void* bufEnd, const json& info)
{
  unsigned rc = m_det->beginrun(xtc, bufEnd, info);
  if (rc) {
    logging::error("Gpu::JungfrauSim::beginrun failed for %s\n", m_para->device);
  }

  // Real modules' constants if given their serials, '_'-separated, else random ones for
  // the three stages.  Range 2 (gain bits 10) is invalid: zeros there make its pixels
  // read 0, as psana's calib_jungfrau_single_panel() does.
  using namespace JungfrauLayout;
  auto const nPix = nPixels();
  std::vector<float> peds(NRanges * nPix, 0.f), gains(NRanges * nPix, 0.f);
  auto const calibSerNo = m_para->kwargs.find("calibSerNo");
  if (calibSerNo != m_para->kwargs.end()) {
    std::vector<std::string> serNos;
    std::vector<unsigned>    segNos;
    std::stringstream ss(calibSerNo->second);
    for (std::string serNo; std::getline(ss, serNo, '_'); ) {
      segNos.push_back(m_para->detSegment + serNos.size());   // As in the cnf's order
      serNos.push_back(serNo);
    }
    auto const calibDet = m_para->kwargs.find("calibDet");
    auto const det = calibDet != m_para->kwargs.end() ? calibDet->second : std::string();
    if (serNos.size() != m_nModules) {
      logging::error("Gpu::JungfrauSim: calibSerNo has %zu serials for %u module(s)",
                     serNos.size(), m_nModules);
      rc = 1;
    }
    else if (fetchJungfrauConstants("pedestals",    serNos, segNos, det, info, peds,  m_warnings) |
             fetchJungfrauConstants("gain_factors", serNos, segNos, det, info, gains, m_warnings)) {
      rc = 1;
    }
    if (rc)  m_error = "failed to fetch calibration constants";
  } else {
    std::mt19937 rng(2);
    std::uniform_real_distribution<float> pedDist(0.f, float((1u << RangeOffset) - 1));
    std::uniform_real_distribution<float> gainDist(0.f, 2.f);
    for (unsigned range : {0u, 1u, 3u}) {
      for (unsigned i = 0; i < nPix; ++i) {
        peds [range * nPix + i] = pedDist(rng);
        gains[range * nPix + i] = gainDist(rng);
      }
    }
  }
  chkError(cudaMemcpy(m_peds_d,  peds.data(),  peds.size()  * sizeof(*m_peds_d),  cudaMemcpyDefault));
  chkError(cudaMemcpy(m_gains_d, gains.data(), gains.size() * sizeof(*m_gains_d), cudaMemcpyDefault));

  static_cast<JungfrauSimDet*>(m_det)->calculateReference(peds, gains);

  return rc;
}

void JungfrauSim::issuePhase2(TransitionId::Value tid)
{
  m_det->gpuDetector()->issuePhase2(tid);
}

float const* JungfrauSim::referenceBuffers() const
{
  return static_cast<JungfrauSimDet*>(m_det)->referenceBuffers();
}

unsigned JungfrauSim::referenceBufCnt() const
{
  return static_cast<JungfrauSimDet*>(m_det)->referenceBufCnt();
}

void JungfrauSim::event(Dgram& dgram, const void* bufEnd, PGPEvent* event, uint64_t count)
{
  constexpr uint32_t lane{0}; // The lane is always 0 for GPU-enabled PGP devices
  DmaBuffer* buffer = &event->buffers[lane];
  size_t size = buffer->size;

  auto const minEventSize{sizeof(TimingHeader) +
                          size_t(m_nModules) * JungfrauLayout::PacketNum * JungfrauData::PacketSize};
  if      (size  < minEventSize)       dgram.xtc.damage.increase(Damage::MissingData);
  else if (size == m_pool->dmaSize())  dgram.xtc.damage.increase(Damage::Truncated);
}

void JungfrauSim::rawEvent(Xtc& xtc, const void* bufEnd)
{
  describeJungfrauRaw(xtc, bufEnd, namesLookup(), NamesId(nodeId, EventNamesIndex));
}

// Gpu::Jungfrau's policies, instantiated here so that they inline.  See ReaderKernels.cuh.
void JungfrauSim::recordEvent(cudaStream_t           stream,
                              unsigned               blocks,
                              unsigned               threads,
                              const EventKernelArgs& args)
{
  if (m_passthru) {
    _event<JungfrauRaw><<<blocks, threads, 0, stream>>>(args, JungfrauRaw{m_moduleIds_d, m_hotCfg, m_hotCtrs_d});
    return;
  }
  auto const hotCfg = m_nModules == 1 ? m_hotCfg : nullptr;
  JungfrauCalib const calib{m_peds_d, m_gains_d, m_nModules, nPixels(), m_moduleIds_d, hotCfg, m_hotCtrs_d};
  _event<JungfrauCalib><<<blocks, threads, 0, stream>>>(args, calib);
}

// The class factory

extern "C" Drp::Gpu::Detector* createDetector(Drp::Parameters& para, Drp::Gpu::MemPoolGpu& pool)
{
  return new JungfrauSim(para, pool);
}
