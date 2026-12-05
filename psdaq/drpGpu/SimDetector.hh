#pragma once

#include "Detector.hh"

#include "xtcdata/xtc/TransitionId.hh"

#include <thread>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>

namespace XtcData {
  class Xtc;
  class Dgram;
}

namespace Drp {
  class Parameters;
  class MemPool;
  namespace Gpu {

    class SimDetector : public Gpu::Detector
    {
    protected:
      SimDetector(Parameters* para, MemPoolGpu* pool, unsigned len=100);
      virtual ~SimDetector();
      void shutdown() override;
      nlohmann::json connectionInfo(const nlohmann::json& msg) override;
      void connectionShutdown() override;
      void connect(const nlohmann::json&, const std::string& collectionId) override;
      void issuePhase2(XtcData::TransitionId::Value) override;
    public:
      float const* referenceBuffers() const override { return m_reference_d; }
      unsigned     referenceBufCnt()  const override { return m_nEvents; }
    protected:
      // A ring of nEvents equal-sized payloads, cycled through by event counter, and room
      // for refElems calibrated elements per event.  sim_l1_verify matches by pebble
      // index modulo nEvents, so nEvents must divide the pebble count.  Call from the
      // constructor: a reducer takes referenceBuffers() at Configure.
      void _loadEvents(unsigned nEvents, const std::vector<uint8_t>& events, size_t refElems);
      // The calibrated result expected for each event, [nEvents][refElems]
      void _loadReference(const std::vector<float>& reference);
      // The device-resident payload for an event counter value, and its size
      virtual size_t _genL1Payload(uint8_t** buffer, size_t index, size_t bufSize);
      // Writes one DMA's payload, after the DmaDsc frame, and returns its size.  The
      // default is the TimingHeader, then for an L1Accept _genL1Payload()'s data; a
      // batched detector puts the TimingHeader in sub-frame 0 instead.
      virtual size_t _genDma(uint8_t* payload_d, const uint8_t* th, size_t thSize,
                             XtcData::TransitionId::Value, uint32_t evtIdx, bool verify);
    private:
      size_t _genTimingHeader(uint8_t* buffer, XtcData::TransitionId::Value);
      void _trigger(uint8_t* buffer, uint32_t dmaSize) const;
      void _eventSimulator();
    protected:
      cudaStream_t                            m_stream;     // The simulator thread's
    private:
      using ms_t = std::chrono::milliseconds;
      std::atomic<bool>                       m_terminate;
      unsigned                                m_nEvents{0};
      size_t                                  m_eventBytes{0};
      size_t                                  m_refElems{0};
      uint8_t*                                m_events_d{nullptr};
      float*                                  m_reference_d{nullptr};
      unsigned                                m_readoutGroup;
      uint32_t                                m_evtCounter;
      unsigned                                m_length;
      SPSCQueue<XtcData::TransitionId::Value> m_eventQueue;
      std::thread                             m_eventThread;
      unsigned                                m_l1Delay;
      ms_t                                    m_suPeriod;
      uint64_t                                m_keepRawPeriod{1000000000}; // ns between keepRaw L1Accepts
      uint64_t                                m_nextKeepRaw{0};             // CLOCK_REALTIME ns
};

  } // Gpu
} // Drp
