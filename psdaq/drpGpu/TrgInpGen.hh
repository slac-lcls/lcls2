#pragma once

#include <cstddef>
#include <vector>
#include <atomic>
#include <thread>

#include <cuda_runtime.h>
#include <cuda/std/atomic>

#include "MemPool.hh"
#include "RingIndex_DtoD.hh"
#include "RingIndex_DtoH.hh"
#include "StageHist.hh"
#include "drp/spscqueue.hh"
#include "psdaq/trigger/src/TriggerPrimitive.hh"
#include "xtcdata/xtc/TransitionId.hh"

namespace Pds {
  class MetricExporter;
  class TimingHeader;
}

namespace Drp {
  namespace Gpu {

class Reader;

struct TrgInpGenMetrics
{
  uint64_t* state    {nullptr};
  uint64_t* rcvWtCtr {nullptr};
  uint64_t* fwdWtCtr {nullptr};

  uint64_t  pndWtCtr        {0};
  uint64_t  pidWtCtr        {0};
  uint64_t  nRcvrSleeps     {0};

  uint64_t  nEvents         {0};
  uint64_t  nDmaRet         {0};
  uint64_t  nHdrMismatch    {0};
  uint64_t  dmaSize         {0};
  uint64_t  dmaBytes        {0};
  uint64_t  latency         {0};
  uint64_t  nNoComRoG       {0};
  uint64_t  nMissingRoGs    {0};
  uint64_t  nTmgHdrError    {0};
  uint64_t  nEvtStatusError {0}; // Reader-reported per-event problems
  uint64_t  nPgpJumps       {0};
};

class TrgInpGen
{
public:
  TrgInpGen(const Parameters&, MemPoolGpu&, const std::shared_ptr<Reader>&,
            Pds::Trg::TriggerPrimitive*, cudaExecutionContext_t,
            const std::atomic<bool>& terminate, const cuda::std::atomic<unsigned>& terminate_d);
  ~TrgInpGen(); // = default;
  int setupMetrics(const std::shared_ptr<Pds::MetricExporter>,
                   std::map<std::string, std::string>& labels);
  bool setup();
  bool startup();
  void start(SPSCQueue<unsigned>& collectorQueue);
  void shutdown();
  void reportHistograms() const { reportStageHist("TrgInpGen", m_hist_d); }
  void resetEventCounter() { m_lastComplete = 0; } // EvtCounter reset
private:
  int _setupGraph();
  cudaGraph_t _recordGraph(cudaStream_t);
  void _receiver(SPSCQueue<unsigned>& collectorQueue);
private:
  MemPoolGpu&                        m_pool;
  Pds::Trg::TriggerPrimitive*        m_triggerPrimitive;
  const std::atomic<bool>&           m_terminate;
  const cuda::std::atomic<unsigned>& m_terminate_d;
  unsigned*                          m_retCode_d;
  unsigned*                          m_state_d;
  unsigned*                          m_index_d;
  StageHist*                         m_hist_d;      // nullptr unless readerHist=1
  StageTime*                         m_time_d;
  uint64_t                           m_timePrev[2];
  cudaStream_t                       m_stream;
  cudaGraphExec_t                    m_graphExec{nullptr}; // Null until setup()
  const std::shared_ptr<Reader>&     m_reader;
  RingIndexDtoD**                    m_readerQueues_d;
  Ptr<RingIndexDtoH>                 m_trgInpGenQueue;
  std::thread                        m_receiverThread;
  uint64_t                           m_lastPid;
  uint64_t                           m_latPid;
  uint32_t                           m_lastComplete;
  XtcData::TransitionId::Value       m_lastTid;
  uint32_t                           m_lastData[6];
  unsigned                           m_breakEvery;  // -k breakEvery=N, 0 = off
  uint64_t                           m_nBreakable;
  const Parameters&                  m_para;
  TrgInpGenMetrics                   m_metrics;
};

  } // Gpu
} // Drp
