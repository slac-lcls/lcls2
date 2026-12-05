#include "SimDetector.hh"
#include "drp/XpmInfo.hh"               // For connectionInfo()
#include "psalg/utils/SysLog.hh"

#include <time.h>
#include <unistd.h>
#include <netdb.h>
#include <arpa/inet.h>
#include <sys/prctl.h>

#ifndef POSIX_TIME_AT_EPICS_EPOCH
#define POSIX_TIME_AT_EPICS_EPOCH 631152000u
#endif

using json = nlohmann::json;
using logging = psalg::SysLog;
using namespace XtcData;
using namespace Pds;
using namespace Drp;
using namespace Drp::Gpu;

static const unsigned EvtCtrMask = 0xffffff;

[[maybe_unused]]
static int _nsSleep(unsigned ns)
{
  struct timespec ts{0, ns};
  return nanosleep(&ts, nullptr);
}


SimDetector::SimDetector(Parameters* para, MemPoolGpu* pool, unsigned len) :
  Detector      (para, pool),
  m_stream      (0),
  m_terminate   (false),
  m_readoutGroup(para->partition),
  m_evtCounter  (0),
  m_length      (len),
  m_eventQueue  (pool->dmaCount()),
  m_l1Delay     (1000000),              // L1Accept delay in us
  m_suPeriod    {1000}                  // SlowUpdate period in ms
{
  if (para->kwargs.find("sim_l1_delay") != para->kwargs.end()) {
    m_l1Delay = std::stoul(para->kwargs.at("sim_l1_delay"));
  }
  if (para->kwargs.find("sim_su_rate") != para->kwargs.end()) {
    auto rate = std::stof(para->kwargs.at("sim_su_rate"));
    m_suPeriod = ms_t{rate ? unsigned(1000./rate) : 0};
  }
  if (para->kwargs.find("sim_keep_raw") != para->kwargs.end()) {
    m_keepRawPeriod = uint64_t(std::stod(para->kwargs.at("sim_keep_raw")) * 1e9);
  }
}

SimDetector::~SimDetector()
{
  if (m_stream) {
    chkError(cudaStreamDestroy(m_stream));
    m_stream = 0;
  }
  shutdown();

  if (m_reference_d)  chkError(cudaFree(m_reference_d));
  if (m_events_d)     chkError(cudaFree(m_events_d));
}

void SimDetector::shutdown()
{
  logging::debug("SimDetector::shutdown");
}

json SimDetector::connectionInfo(const json& msg)
{
  logging::debug("SimDetector::connectionInfo");

  // Reset the event queue
  m_eventQueue.startup();

  m_terminate.store(false, std::memory_order_release);

  // Start the event simulator
  m_eventThread = std::thread(&SimDetector::_eventSimulator, this);

  logging::debug("SimDetector::connectionInfo: end");

  json result = xpmInfo(-1u);
  return result;
}

void SimDetector::connectionShutdown()
{
  logging::debug("SimDetector::connectionShutdown");

  // Unblock the record queue
  m_eventQueue.shutdown();

  m_terminate.store(true, std::memory_order_release);

  if (m_eventThread.joinable()) {
    m_eventThread.join();
    logging::info("Event simulator thread finished");
  }
}

// setup up device to receive data over pgp
void SimDetector::connect(const json& connect_json, const std::string& collectionId)
{
  logging::debug("SimDetector::connect: this %p", this);

  m_readoutGroup = connect_json["body"]["drp"][collectionId]["det_info"]["readout"];

  std::map<std::string,std::string>::iterator it = m_para->kwargs.find("sim_length");
  if (it != m_para->kwargs.end())
    m_length = stoi(it->second) * sizeof(uint32_t); // Convert to bytes

  logging::debug("SimDetector::connect: end this %p", this);
}

void SimDetector::issuePhase2(TransitionId::Value tid)
{
  logging::debug("SimDetector::issuePhase2: this %p, tid %s", this, TransitionId::name(tid));
  m_eventQueue.push(tid);
}

size_t SimDetector::_genTimingHeader(uint8_t* buffer, TransitionId::Value tid)
{
  timespec ts;
  clock_gettime(CLOCK_REALTIME, &ts);
  ts.tv_sec -= POSIX_TIME_AT_EPICS_EPOCH;
  uint64_t pid{uint64_t(ts.tv_sec) * 14000000/13 + (uint64_t(ts.tv_nsec) * 14)/13000};
  auto th = (TimingHeader*)buffer;
  *(uint64_t*)th = (uint64_t(tid)<<56) | (pid & ((1ul << 56) - 1)); // PulseId
  th->time       = TimeStamp(ts);
  th->env        = 1 << m_readoutGroup;
  // As the XPM marks a readout group's raw-prescaled L0s (TransitionBase::keepRaw())
  uint64_t const now{uint64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec};
  if (tid == TransitionId::L1Accept && m_keepRawPeriod && now >= m_nextKeepRaw) {
    th->env     |= 1 << 22;
    m_nextKeepRaw = now + m_keepRawPeriod;
  }
  th->evtCounter = m_evtCounter;
  th->_opaque[0] = 0;
  th->_opaque[1] = 0;

  m_evtCounter = (m_evtCounter + 1) & EvtCtrMask;
  return sizeof(*th);
}

void SimDetector::_loadEvents(unsigned nEvents, const std::vector<uint8_t>& events, size_t refElems)
{
  auto& memPool = *m_pool->getAs<MemPoolGpu>();
  if (nEvents == 0 || events.size() % nEvents) {
    logging::critical("Simulator: %zu bytes do not divide into %u events", events.size(), nEvents);
    abort();
  }
  if (memPool.nbuffers() % nEvents) {
    logging::critical("Pebble count %u is not a multiple of the simulator's %u events",
                      memPool.nbuffers(), nEvents);
    abort();
  }
  m_nEvents    = nEvents;
  m_eventBytes = events.size() / nEvents;
  m_refElems   = refElems;
  if (m_events_d)     chkError(cudaFree(m_events_d));
  if (m_reference_d)  chkError(cudaFree(m_reference_d));
  chkError(cudaMalloc(&m_events_d,                events.size() * sizeof(*m_events_d)));
  chkError(cudaMemcpy( m_events_d, events.data(), events.size() * sizeof(*m_events_d), cudaMemcpyDefault));
  chkError(cudaMalloc(&m_reference_d, nEvents * refElems * sizeof(*m_reference_d)));
}

void SimDetector::_loadReference(const std::vector<float>& reference)
{
  if (reference.size() != m_nEvents * m_refElems) {
    logging::critical("Simulator: reference of %zu elements, expected %u x %zu",
                      reference.size(), m_nEvents, m_refElems);
    abort();
  }
  chkError(cudaMemcpy(m_reference_d, reference.data(), reference.size() * sizeof(*m_reference_d), cudaMemcpyDefault));
}

size_t SimDetector::_genL1Payload(uint8_t** buffer, size_t index, size_t bufSize)
{
  *buffer = m_events_d + (index % m_nEvents) * m_eventBytes;
  return ((bufSize > 0) && (bufSize < m_eventBytes)) ? bufSize : m_eventBytes;
}

size_t SimDetector::_genDma(uint8_t* payload_d, const uint8_t* th, size_t thSize,
                            TransitionId::Value tid, uint32_t evtIdx, bool verify)
{
  size_t dmaSize{thSize};
  if (tid == TransitionId::L1Accept) {
    uint8_t* data_d;
    auto dataSize = _genL1Payload(&data_d, evtIdx, 0); // @todo: Not supporting partial events for now: m_length);
    if (verify) {  // Avoid overhead by not injecting data if it's not going to be verified
      chkError(cudaMemcpyAsync(payload_d + thSize, data_d, dataSize, cudaMemcpyDefault, m_stream));
    }
    dmaSize += dataSize;
  }
  chkError(cudaMemcpyAsync(payload_d, th, thSize, cudaMemcpyDefault, m_stream));
  return dmaSize;
}

void SimDetector::_trigger(uint8_t* dmaBuffer, uint32_t dmaSize) const
{
  DmaDsc dmaDsc{0x02000000, dmaSize};

  // Write the dmaSize to the 2nd word of the DMA buffer
  chkError(cudaMemcpyAsync((void*)dmaBuffer, &dmaDsc, sizeof(dmaDsc), cudaMemcpyDefault, m_stream));
}

void SimDetector::_eventSimulator()
{
  logging::info("Event simulator is starting with process ID %lu\n", syscall(SYS_gettid));
  if (prctl(PR_SET_NAME, "drp_gpu/EvtSim", 0, 0, 0) == -1) {
    perror("prctl");
  }

  auto& memPool = *m_pool->getAs<MemPoolGpu>();
  chkError(cudaSetDevice(memPool.context().deviceNo()));
  chkError(cuCtxSetCurrent(memPool.context().context()));

  // Get the range of priorities available [ greatest_priority, lowest_priority ]
  int prioLo;
  int prioHi;
  chkError(cudaDeviceGetStreamPriorityRange(&prioLo, &prioHi));
  int prio{prioLo};
  logging::debug("Event simulator stream priority (range: LOW: %d to HIGH: %d): %d", prioLo, prioHi, prio);

  // Create a GPU stream in the event simulator thread context
  // The lowest priority is to inject more events into the system
  chkFatal(cudaStreamCreateWithPriority(&m_stream, cudaStreamNonBlocking, prio));

  bool verify{m_para->kwargs.find("sim_l1_verify") != m_para->kwargs.end()};
  bool running{false};
  auto suTime{fast_monotonic_clock::now()};
  auto panel{memPool.panel()};
  auto& coreRegs{panel->coreRegs};
  unsigned dmaIdx{0};
  uint32_t dmaCntMsk{memPool.dmaCount() - 1};
  std::vector<uint8_t> thBuffer(sizeof(TimingHeader)); // No default constructor for TimingHeader
  auto frameSize{coreRegs.dmaDataBytes()};
  auto dmaBuffers{panel->dmaBuffers};
  while (!m_terminate.load(std::memory_order_acquire)) {
    // Wait for a new transition to appear from the "control level"
    TransitionId::Value tid;
    if (!m_eventQueue.pop(tid))  continue;

    // An L1Accept queued while a Disable was arriving: the timing system would not send it
    if (tid == TransitionId::L1Accept && !running)  continue;

    // Reset the DMA buffer index to be consistent with Reader::_handleDMA()
    if (tid == TransitionId::Configure) {
      dmaIdx       = 0;
      m_evtCounter = 0;
    } else if (tid == TransitionId::BeginRun) {
      m_evtCounter = 1;                 // Compensate for the ClearReadout sent before BeginRun
    }

    // Wait for DMA buffer to become ready for writing
    volatile uint8_t* const wrEnReg{coreRegs.registers() + coreRegs.freeListOffset(dmaIdx)};
    auto dmaBuffer = dmaBuffers[dmaIdx];
    //printf("*** SimDetector::evtSim: dmaIdx %u, dmaBuffer %p\n", dmaIdx, dmaBuffer);
    //printf("*** SimDetector::evtSim: Wait for wrEnReg[%u] %p\n", dmaIdx, wrEnReg);
    while (*wrEnReg == 0) { // || (hndShk != 0)) {
      if (m_terminate.load(std::memory_order_acquire))
        break;
    }
    if (m_terminate.load(std::memory_order_acquire))
      break;

    asm volatile("mfence" ::: "memory");
    *wrEnReg = 0;                       // Disable "DMAs" to this buffer

    auto evtIdx = m_evtCounter;         // Fetch this before it's incremented in _genTimingHeader
    auto thSize = _genTimingHeader(thBuffer.data(), tid);
    // The payload follows the first DMA frame, which holds the DmaDsc
    auto dmaSize = _genDma(dmaBuffer + frameSize, thBuffer.data(), thSize, tid, evtIdx, verify);
    // Trigger the DMA completion "doorbell" by writing the total data size into the DmaDsc size word
    _trigger(dmaBuffer, dmaSize);
    dmaIdx = (dmaIdx + 1) & dmaCntMsk;

    if (running) {
      auto t{fast_monotonic_clock::now()};
      if ((m_suPeriod > ms_t{0}) && (t - suTime > m_suPeriod)) {
        m_eventQueue.push(TransitionId::SlowUpdate);
        suTime = t;
      }
    }

    // Prepare next event
    switch (tid) {
      case TransitionId::Enable:
        if (m_suPeriod > ms_t{0})  m_eventQueue.push(TransitionId::SlowUpdate);
        m_eventQueue.push(TransitionId::L1Accept);
        running = true;
        break;
      case TransitionId::Disable:
        running = false;
        break;
      case TransitionId::L1Accept:
        if (running) {
          if (m_l1Delay)  usleep(m_l1Delay);
          m_eventQueue.push(TransitionId::L1Accept);
        }
        break;
      default:
        break;
    }
  }

  // Clean up
  if (m_stream) {
    chkError(cudaStreamDestroy(m_stream));
    m_stream = 0;
  }

  logging::info("Event simulator thread is exiting");
}
