#pragma once

#include <deque>
#include <memory>
#include <thread>
#include <atomic>
#include <cuda_runtime.h>
#include <cuda/std/atomic>
#include <nlohmann/json.hpp>
#include "drp/DrpBase.hh"
#include "drp/spscqueue.hh"
#include "Reader.hh"
#include "TrgInpGen.hh"
#include "Reducer.hh"
#include "FileWriter.hh"

class ZmqContext;

namespace XtcData {
  class Dgram;
  class Timestamp;
}
namespace Pds {
  class MetricExporter;
  namespace Eb {
    class TebContributor;
    class ResultDgram;
  }
}

namespace Drp {
  namespace Gpu {

class Detector;
class MemPoolGpu;

struct TebReceiverMetrics
{
  uint64_t cmpCtr          {0};
  uint64_t recCtr          {0};
  uint64_t reducerStarts   {0};
  uint64_t reducerReceives {0};
  uint64_t reducerErrors   {0};         // Events whose Reducer returned a non-zero code
  uint64_t reducedBytes    {0};         // Reduced payload, headers excluded
  uint64_t reducerInBytes  {0};         // What the detector sent for those events
  uint64_t freeCtr         {0};
  uint64_t reducerVetoed   {0};         // Vetoed events dispatched for algo book-keeping
};

using ResultTuple = std::tuple<unsigned, const Pds::Eb::ResultDgram*>;

class TebReceiver: public Drp::TebReceiverBase
{
public:
  TebReceiver(const Parameters&, DrpBase&, const std::atomic<bool>& terminate);
  ~TebReceiver() override;
  FileWriterBase& fileWriter() override { return *m_fileWriter; }
  SmdWriterBase& smdWriter() override { return *m_smdWriter; };
  int setup(cudaExecutionContext_t green_ctx);
  void teardown();
  void unconfigure() override;
protected:
  int setupMetrics(const std::shared_ptr<Pds::MetricExporter>,
                   std::map<std::string, std::string>& labels) override;
  void complete(unsigned index, const Pds::Eb::ResultDgram&) override;
private:
  enum class Reduce { None, Data, Vetoed };
  Reduce _reduce(const Pds::Eb::ResultDgram& result, bool broken) const;
  void _recorder(cudaExecutionContext_t green_ctx);
  void _writeDgram(XtcData::Dgram*, const FileWriter::Part* parts, unsigned nParts);
  void _release(bool all);
private:
  struct Release
  {
    unsigned       index;
    bool           raw;                 // Holds a prescale slot
    Pds::EbDgram*  trDgram;             // Transition buffer, or nullptr
    cudaEvent_t    copied;              // Recorded after the copies out of it
  };
  static constexpr size_t MaxReleases = 64;
  Pds::Eb::MebContributor&         m_mon;
  const std::atomic<bool>&         m_terminate;
  cudaStream_t                     m_stream;
  std::unique_ptr<FileWriter>      m_fileWriter;
  std::deque<Release>              m_releases;    // Awaiting the copies out of them, oldest first
  std::vector<cudaEvent_t>         m_copyEvents;  // A ring of MaxReleases, one per Release
  unsigned                         m_copyNext;    // m_copyEvents' next to record
  unsigned                         m_rawsHeld;    // Prescale slots among m_releases
  std::unique_ptr<Drp::SmdWriter>  m_smdWriter;
  unsigned                         m_worker;      // For cycling through reducers
  SPSCQueue<ResultTuple>           m_recordQueue;
  std::vector<uint8_t>             m_bypassResults; // ResultDgram copies, by pebble index
  std::shared_ptr<TrgInpGen>       m_trgInpGen;
  std::thread                      m_recorderThread;
  const Parameters&                m_para;
  TebReceiverMetrics               m_metrics;
  uint64_t                         m_ratioPrev[2];  // {reducedBytes, reducerInBytes} at the last scrape
};

class PGPDrp : public DrpBase
{
public:
  PGPDrp(Parameters&, MemPoolGpu&, Detector&, ZmqContext&);
  virtual ~PGPDrp();
  std::string configure(const nlohmann::json& msg);
  unsigned unconfigure();
  std::string startup(XtcData::Xtc& xtc, const void* be);
  bool reducerStart(unsigned wkr, unsigned& index) const
    { return m_reducer->start(wkr, index); }
  bool reducerReceive(unsigned wkr, ReducerTuple* items) const
    { return m_reducer->receive(wkr, items); }
  void reducerEvent(XtcData::Xtc& xtc, const void* be, size_t sz)
    { m_reducer->event(xtc, be, sz); }
  // For the recorder, which has no Detector of its own
  bool detPassthru() const
    { return m_det.passthru(); }
  void detRawEvent(XtcData::Xtc& xtc, const void* be)
    { m_det.rawEvent(xtc, be); }
  // The prescale slot the device claimed for this event, or NoRawSlot
  unsigned rawSlot(unsigned index) const;
  void freeBuffers(unsigned idx);
  void reducerDump() const
    { m_reducer->dump(); }
  bool reducerWantsVetoed() const
    { return m_reducer->wantsVetoed(); }
private:
  int _setupMetrics(const std::shared_ptr<Pds::MetricExporter>);
  void _setupGreenContexts(MemPoolGpu& memPool);
  void _collector();
  uint32_t _hdrWord(unsigned index, size_t (*slot)(size_t)) const;
private:
  const Parameters&            m_para;
  Detector&                    m_det;
  cudaExecutionContext_t       m_green_ctx[4];  // Reader, TrgInpGen, Reducer, recorder
  std::atomic<bool>            m_terminate;
  cuda::std::atomic<unsigned>* m_terminate_d;
  std::shared_ptr<Reader>      m_reader;
  std::unique_ptr<TrgInpGen>   m_trgInpGen;
  std::unique_ptr<Reducer>     m_reducer;
  std::thread                  m_collectorThread;
  uint64_t                     m_nNoTrDgrams;
  uint64_t                     m_nColBlocks;
};

  } // Gpu
} // Drp
