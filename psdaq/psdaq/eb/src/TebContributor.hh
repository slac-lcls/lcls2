#ifndef Pds_Eb_TebContributor_hh
#define Pds_Eb_TebContributor_hh

#include "eb.hh"

#include "psdaq/service/EbDgram.hh"

#include "BatchManager.hh"
#include "EbLfClient.hh"
#include "drp/spscqueue.hh"
#include "psdaq/service/fast_monotonic_clock.hh"

#include <cstdint>
#include <memory>
#include <vector>
#include <atomic>
#include <thread>
#include <list>
#include <mutex>


namespace Pds {
  class MetricExporter;
  class EbDgram;

  namespace Eb {

    using BatchQueue = SPSCQueue<const Pds::EbDgram*>;
    using time_point_t = std::chrono::time_point<fast_monotonic_clock>;

    class EbCtrbInBase;
    struct CtrbBatch
    {
      CtrbBatch(const Pds::EbDgram* dgram);

    public:
      unsigned            entries;
      time_point_t        tStart;
      const Pds::EbDgram* start;
      const Pds::EbDgram* end;
    };

    class TebContributor
    {
    public:
      TebContributor(const TebCtrbParams&, unsigned numBuffers);
      ~TebContributor();
    public:
      int         resetCounters();
      int         connect(const std::shared_ptr<MetricExporter> exporter);
      int         configure();
      void        unconfigure();
      void        disconnect();
      void        startup(EbCtrbInBase&);
      void        shutdown();
    public:
      void        process(const Pds::EbDgram* datagram);
      unsigned    index(const Pds::EbDgram* datagram) const;
      void*       fetch(unsigned index) const;
      void        process(unsigned index);
      bool        timeout();
    public:
      BatchQueue& pending()  { return _pending; }
      // For reporting the outbound Tx accounting, which says whether an Input
      // this DRP believes it sent was accepted and then failed in flight.
      const std::vector<EbLfCltLink*>& links() const  { return _links; }
    private:
      int        _setupMetrics(const std::shared_ptr<MetricExporter>);
      void       _flush();
      void       _post(const Pds::EbDgram* nonEvent);
      void       _post(const CtrbBatch& batch);
    public:
      using listU32_t = std::list<uint32_t>;
    private:
      const TebCtrbParams&      _prms;
      BatchManager              _batMan;
      EbLfClient                _transport;
      std::mutex                _linksMtx; // Guards _links for the metrics
      std::vector<EbLfCltLink*> _links;
      unsigned                  _sweepIdx{0};
      std::vector<listU32_t >   _trBuffers;
      unsigned                  _id;
      unsigned                  _numEbs;
      BatchQueue                _pending; // Time ordered list of completed batches
      CtrbBatch                 _batch;
      uint64_t                  _previousPid;   // Of the last dgram processed, of any kind
      unsigned                  _pidErrors;
    private:
      mutable uint64_t          _eventCount;
      mutable uint64_t          _batchCount;
      mutable uint64_t          _pendingSize;
      mutable uint64_t          _latPid;
      mutable int64_t           _latency;
      mutable uint64_t          _age;
      mutable uint64_t          _entries;
    private:
      std::atomic<bool>         _running;
      std::thread               _rcvrThread;
    };
  };
};

inline
unsigned Pds::Eb::TebContributor::index(const Pds::EbDgram* dgram) const
{
  unsigned offset = reinterpret_cast<const char*>(dgram) -
                    static_cast<const char*>(_batMan.batchRegion());
  uint32_t idx    = offset / _prms.maxInputSize;
  return idx;
}

inline
void* Pds::Eb::TebContributor::fetch(unsigned index) const
{
  return _batMan.fetch(index);
}

inline
void Pds::Eb::TebContributor::process(unsigned index)
{
  process(static_cast<Pds::EbDgram*>(fetch(index)));
}

#endif
