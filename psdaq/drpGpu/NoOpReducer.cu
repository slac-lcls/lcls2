#include "NoOpReducer.hh"

#include "MemPool.hh"
#include "Detector.hh"
#include "drp/drp.hh"
#include "xtcdata/xtc/VarDef.hh"
#include "xtcdata/xtc/DescData.hh"
#include "psalg/utils/SysLog.hh"

using logging = psalg::SysLog;
using namespace XtcData;
using namespace Drp::Gpu;

struct noop_domain{ static constexpr char const* name{"NoOpReducer"}; };
using noop_scoped_range = nvtx3::scoped_range_in<noop_domain>;


namespace Drp {
  namespace Gpu {

class NoOpReducerDef : public VarDef
{
public:
  enum index { noOp };

  NoOpReducerDef()
  {
    NameVec.push_back({"noOp", Name::UINT8, 1});
  }
};

  } // Gpu
} // Drp


NoOpReducer::NoOpReducer(const Parameters& para, const MemPoolGpu& pool, Detector& det) :
  ReducerAlgo(para, pool, det),
  m_refBufs_d(nullptr),
  m_refBufCnt(0)
{
  auto const verify = para.kwargs.find("sim_l1_verify");
  unsigned long doVerify{0};
  if (verify != para.kwargs.end()) {
    size_t pos{0};
    try { doVerify = std::stoul(verify->second, &pos); } catch (const std::logic_error&) {}
    if (pos == 0 || pos != verify->second.size()) {
      logging::critical("-k sim_l1_verify=%s: must be 0 or 1", verify->second.c_str());
      abort();
    }
  }
  if (doVerify) {
    m_refBufs_d = det.gpuDetector()->referenceBuffers();
    m_refBufCnt = det.gpuDetector()->referenceBufCnt();
    if (!m_refBufs_d)
      logging::warning("NoOpReducer: sim_l1_verify ignored: %s has no reference", para.detType.c_str());
    else
      logging::info("NoOpReducer: verifying against %u reference events", m_refBufCnt);
  }

  // Workers' graphs run concurrently, so each needs its own counters.  Allocated here
  // because cudaMalloc isn't allowed while recordGraph()'s stream is capturing.
  m_counters_d.resize(para.nworkers, nullptr);
  for (auto& counters : m_counters_d) {
    chkError(cudaMalloc(&counters, sizeof(*counters)));
    chkError(cudaMemset( counters, 0, sizeof(*counters)));
  }
}

NoOpReducer::~NoOpReducer()
{
  for (auto counters : m_counters_d)  chkError(cudaFree(counters));
}

// GPU kernel for actually performing the data reduction
// In this case, the calibrated data is just copied to the output buffer
static __global__
void _reduce(unsigned  const* const __restrict__ state,
             unsigned  const* const __restrict__ index,
             float     const* const __restrict__ calibBuffers,
             size_t    const                     calibBufsCnt,
             uint8_t*  const        __restrict__ dataBuffers,
             size_t    const                     dataBufsCnt,
             float     const* const __restrict__ refBuffers,
             unsigned  const                     refBufCnt,
             NoOpCounters* const    __restrict__ counters)
{
  if (*state == 1) {
    int tid    = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    unsigned const idx{*index};         // Dereference only once
    float const* const __restrict__ calib = &calibBuffers[idx * calibBufsCnt];
    float*       const __restrict__ data  = (float*)(&dataBuffers[idx * dataBufsCnt]);
    float const* const __restrict__ ref   = refBuffers ? &refBuffers[(idx % refBufCnt) * calibBufsCnt] : nullptr;
    for (unsigned i = tid; i < calibBufsCnt; i += stride) {
      if (ref && (calib[i] != ref[i])) {
        atomicAdd(&counters->errCnt, 1);
      }
      data[i] = calib[i];
    }
  }
}

// Runs after _reduce by graph order, so every block's copy and count are done
static __global__
void _finish(unsigned  const* const __restrict__ state,
             unsigned  const* const __restrict__ index,
             size_t    const                     calibBufsCnt,
             uint8_t*  const        __restrict__ dataBuffers,
             size_t    const                     dataBufsCnt,
             NoOpCounters* const    __restrict__ counters,
             unsigned* const        __restrict__ retCode)
{
  if (*state == 1) {
    // No raw block: in pass-through PassthruShim runs instead
    auto const extent = reducerSizeWord(dataBuffers, dataBufsCnt, 0, *index);
    *extent = calibBufsCnt * sizeof(float);
    *retCode = counters->errCnt;        // Count of mismatched elements
    counters->errCnt = 0;               // Reset for next time
  }
}

// This routine records the graph that does the data reduction
void NoOpReducer::recordGraph(cudaStream_t       stream,
                              unsigned*    const state_d,
                              unsigned*    const index_d,
                              float const* const calibBuffers_d,
                              size_t       const calibBufsCnt,
                              uint8_t*     const dataBuffers_d,
                              size_t       const dataBufsCnt,
                              unsigned*    const retCode)
{
  // @todo: Use green context SM splitting results here
  cudaDeviceProp prop;
  chkError(cudaGetDeviceProperties(&prop, m_pool.context().deviceNo()));
  const auto tpSM{prop.maxThreadsPerMultiProcessor};
  unsigned nSMs;
  switch (tpSM) {
    case 1536:  nSMs = 20;  break;
    case 2048:  nSMs = 10;  break;
    default:
      logging::critical("Unexpected number of threads per MultiProcessor %u", tpSM);
      abort();
  };
  const auto maxBpSM{prop.maxBlocksPerMultiProcessor};
  auto nThrs{tpSM/maxBpSM}; //{32}; // @todo: Find from green context
  auto nBlks{nSMs*maxBpSM}; //20*48;
  printf("*** NoOpReducer blocks %u * threads %u = %u threads\n", nBlks, nThrs, nBlks * nThrs);

  if (m_nGraphs >= m_counters_d.size()) {
    logging::critical("NoOpReducer: more graphs recorded than the %zu workers", m_counters_d.size());
    abort();
  }
  auto const counters = m_counters_d[m_nGraphs++];      // Recorded once per worker, in order
  _reduce<<<nBlks, nThrs, 0, stream>>>(state_d,
                                       index_d,
                                       calibBuffers_d,
                                       calibBufsCnt,
                                       dataBuffers_d,
                                       dataBufsCnt,
                                       m_refBufs_d,
                                       m_refBufCnt,
                                       counters);
  chkError(cudaGetLastError(), "Launch of _reduce kernel failed");
  _finish<<<1, 1, 0, stream>>>(state_d,
                               index_d,
                               calibBufsCnt,
                               dataBuffers_d,
                               dataBufsCnt,
                               counters,
                               retCode);
  chkError(cudaGetLastError(), "Launch of _finish kernel failed");
}

int NoOpReducer::configure(const nlohmann::json& configureMsg,
                           const nlohmann::json& connectMsg,
                           size_t                collectionId)
{
  logging::info("NoOpReducer::configure(configure_json, connect_json, collection_id)");

  return 0;
}

unsigned NoOpReducer::configure(Xtc& xtc, const void* bufEnd)
{
  logging::info("NoOpReducer::configure(xtc, bufEnd)");

  // Set up the names for L1Accept data
  Alg alg("noOp", 0, 0, 0);
  NamesId namesId(m_det.nodeId, ReducerNamesIndex);
  Names& names = *new(xtc, bufEnd) Names(bufEnd,
                                         m_para.detName.c_str(), alg,
                                         m_para.detType.c_str(), m_para.serNo.c_str(), namesId, m_para.detSegment);
  NoOpReducerDef reducerDef;
  names.add(xtc, bufEnd, reducerDef);
  m_det.namesLookup()[namesId] = NameIndex(names);

 return 0;
}

void NoOpReducer::event(Xtc& xtc, const void* bufEnd, unsigned dataSize)
{
  // The Xtc header is constructed in the CPU's pebble buffer, but this buffer
  // is not used to hold all of the data.  However, bufEnd has to point to a
  // location that makes it appear that the buffer is large enough to contain
  // both the header and data so that the Xtc allocate in data.set_array_shape()
  // can succeed.  This may be larger than the pebble buffer and we therefore
  // must be careful not to write beyond its end.
  //printf("*** NoOpReducer event: xtc %p, extent %u, size %u", &xtc, xtc.extent, dataSize);

  // Data is Reduced data
  NamesId namesId(m_det.nodeId, ReducerNamesIndex);

  // CreateData places into the Xtc, in one contiguous block:
  // - the ShapesData Xtc
  // - the Shapes Xtc with its payload
  // - the Data Xtc (the payload of which is on the GPU)
  CreateData data(xtc, bufEnd, m_det.namesLookup(), namesId);

  // Update the header with the size and shape of the data payload.
  // This does not write beyond the Xtc header in the pebble buffer.
  unsigned dataShape[MaxRank] = { dataSize };
  data.set_array_shape(NoOpReducerDef::noOp, dataShape);
}

// The class factory

extern "C" Drp::Gpu::ReducerAlgo* createReducer(const Drp::Parameters&      para,
                                                const Drp::Gpu::MemPoolGpu& pool,
                                                Drp::Gpu::Detector&         det)
{
  return new Drp::Gpu::NoOpReducer(para, pool, det);
}
