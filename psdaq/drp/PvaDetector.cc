#include "PvaDetector.hh"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <memory>
#include <getopt.h>
#include <cassert>
#include <bitset>
#include <chrono>
#include <unistd.h>
#include <map>
#include <algorithm>
#include <limits>
#include <thread>
#include <fstream>      // std::ifstream
#include <cctype>       // std::isspace
#include <regex>
#include <sys/prctl.h>
#include <Python.h>
#include "psdaq/aes-stream-drivers/DataDriver.h"
#include "TebReceiver.hh"
#include "RunInfoDef.hh"
#include "xtcdata/xtc/Damage.hh"
#include "xtcdata/xtc/DescData.hh"
#include "xtcdata/xtc/ShapesData.hh"
#include "xtcdata/xtc/NamesLookup.hh"
#include "psdaq/service/kwargs.hh"
#include "psdaq/service/EbDgram.hh"
#include "psdaq/service/Json2Xtc.hh"
#include "psdaq/eb/src/TebContributor.hh"
#include "psdaq/service/Affinity.hh"
#include "psalg/utils/SysLog.hh"
#include "psalg/utils/trim.hh"
#include "psdaq/epicstools/EpicsPVA.hh"

#ifndef POSIX_TIME_AT_EPICS_EPOCH
#define POSIX_TIME_AT_EPICS_EPOCH 631152000u
#endif

using namespace XtcData;
using namespace Pds;
using json = nlohmann::json;
using logging = psalg::SysLog;
using ms_t = std::chrono::milliseconds;
using us_t = std::chrono::microseconds;

namespace Drp {

struct PvParameters : public Parameters
{
    std::vector<std::string> pvSpecs;
    std::string              serNoArg;  // Serial number given with -S
};

namespace {
    // One-shot get: no monitor callback, so no monitor is started
    class SerialNumberPv : public Pds_Epics::EpicsPVA
    {
    public:
        SerialNumberPv(const std::string& provider, const std::string& pvName) :
            EpicsPVA(provider.c_str(), pvName.c_str(), nullptr) {}
        std::string get(unsigned tmo)
        {
            if (!getComplete(tmo))  return {};
            if (!_strct)            return {};
            std::string serNo;
            if (auto scalar = _strct->getSubField<pvd::PVScalar>("value")) {
                serNo = scalar->getAs<std::string>();
            } else if (auto array = _strct->getSubField<pvd::PVScalarArray>("value")) {
                // e.g., a char waveform record
                pvd::shared_vector<const int8_t> chars;
                array->getAs<int8_t>(chars);
                for (auto ch : chars) {
                    if (ch == 0)  break;
                    serNo += static_cast<char>(ch);
                }
            } else {
                logging::error("PV %s 'value' field has unsupported type", name().c_str());
                return {};
            }
            return psalg::strip(serNo);
        }
    };

    //  Read the detector serial number from <prefix>SerialNumber_RBV.
    //  prefix is of the form "[<provider>/]<EPICS prefix>", provider defaults to "ca".
    //  Returns an empty string and sets error if the PV can't be read or is empty.
    std::string readSerialNumber(const std::string& prefix, std::string& error)
    {
        std::string provider = "ca";
        std::string pvName   = prefix;
        auto pos = pvName.find("/");
        if (pos != std::string::npos) {
            provider = pvName.substr(0, pos);
            pvName   = pvName.substr(pos+1);
        }
        pvName += "SerialNumber_RBV";
        const unsigned tmo = 5;   // seconds
        std::string serNo;
        try {
            SerialNumberPv pv(provider, pvName);
            serNo = pv.get(tmo);
            if (serNo.empty()) {
                error = "No serial number read from PV " + pvName + " (unreachable or empty)";
            } else {
                logging::info("Serial number '%s' read from PV %s", serNo.c_str(), pvName.c_str());
            }
        }
        catch (std::exception& e) {
            error = "Failed to read PV " + pvName + ": " + e.what();
            serNo.clear();
        }
        return serNo;
    }

    //  Determine the serial number of a non-'pv' (-D) detector.
    //  With -k prefix=<PFX>, it must be read from <PFX>SerialNumber_RBV: failing
    //  to read it, or a mismatch with -S, is an error (no fallback to -S).
    //  Without a prefix, -S is used.
    //  Returns an empty string on success, else an error message.
    std::string getSerialNumber(const PvParameters& para, std::string& serNo)
    {
        auto it = para.kwargs.find("prefix");
        if (it == para.kwargs.end() || it->second.empty()) {
            if (para.serNoArg.empty()) {
                return "-D " + para.detType + ": serial number not available: "
                       "specify -k prefix=<PFX> to read <PFX>SerialNumber_RBV, or -S";
            }
            serNo = para.serNoArg;
            return {};
        }
        std::string error;
        serNo = readSerialNumber(it->second, error);
        if (serNo.empty())  return error;
        if (!para.serNoArg.empty() && para.serNoArg != serNo) {
            return "Serial number '" + serNo + "' read from EPICS differs from -S '" +
                   para.serNoArg + "'";
        }
        return {};
    }
} // anonymous namespace

};

static const TimeStamp TimeMax(std::numeric_limits<unsigned>::max(),
                               std::numeric_limits<unsigned>::max());
static unsigned tsMatchDegree = 2;      // Exact matching

//
//  Put all the ugliness of non-global timestamps here
//
static int _compare(const TimeStamp& ts1,
                    const TimeStamp& ts2) {
  int result = 0;

  // Ignore timestamp values and always declare they match
  if ((tsMatchDegree == 0) && !(ts2 == TimeMax))
      return result;

  // "Fuzzy" matching
  if (tsMatchDegree == 1) {
    /*
    **  Mask out the fiducial
    */
    const uint64_t mask = 0xfffffffffffe0000ULL;
    uint64_t ts1m = ts1.value()&mask;
    uint64_t ts2m = ts2.value()&mask;

    const uint64_t delta = 10000000; // 10 ms!
    if      (ts1m > ts2m)  result = ts1m - ts2m > delta ?  1 : 0;
    else if (ts2m > ts1m)  result = ts2m - ts1m > delta ? -1 : 0;

    return result;
  }

  // Exact matching
  if      (ts1 > ts2) result = 1;
  else if (ts2 > ts1) result = -1;
  return result;
}


namespace Drp {

static PyObject* pyCheckErr(PyObject* obj)
{
    if (!obj) {
        PyErr_Print();
        logging::critical("*** python error");
        abort();
    }
    return obj;
}

static const Name::DataType xtype[] = {
  Name::UINT8 , // pvBoolean
  Name::INT8  , // pvByte
  Name::INT16 , // pvShort
  Name::INT32 , // pvInt
  Name::INT64 , // pvLong
  Name::UINT8 , // pvUByte
  Name::UINT16, // pvUShort
  Name::UINT32, // pvUInt
  Name::UINT64, // pvULong
  Name::FLOAT , // pvFloat
  Name::DOUBLE, // pvDouble
  Name::CHARSTR, // pvString
};

struct DataDsc {
    uint32_t shape[MaxRank];
    void*    data;
};

    namespace {
        class RawDef : public VarDef
        {
        public:
            enum index { field };
            RawDef(std::string& field, Name::DataType dType, int rank)
            {
                NameVec.push_back({field.c_str(), dType, rank});
            }
        };

        class InfoDef : public VarDef
        {
        public:
            enum index { keys, detName };
            InfoDef(std::string& detName)
            {
                NameVec.push_back({"keys",          Name::CHARSTR, 1});
                NameVec.push_back({detName.c_str(), Name::CHARSTR, 1});
            }
        };
    };

// ---

std::mutex PvMonitor::m_commonMutex;

PvMonitor::PvMonitor(const PvParameters&      para,
                     const std::string&       alias,
                     const std::string&       pvName,
                     const std::string&       provider,
                     const std::string&       request,
                     const std::string&       field,
                     unsigned                 id,
                     size_t                   nBuffers,
                     size_t                   bufferSize,
                     unsigned                 type,
                     size_t                   nelem,
                     size_t                   rank,
                     uint32_t                 firstDim,
                     const std::atomic<bool>& running,
                     PvDetector&              pvDetector) :
    Pds_Epics::PvMonitorBase(pvName, provider, request, field),
    m_para                  (para),
    m_state                 (NotReady),
    m_id                    (id),
    m_type                  (type),
    m_nelem                 (nelem),
    m_rank                  (rank),
    m_payloadSize           (0),
    m_bufferSize            (bufferSize),
    m_firstDimOverride      (firstDim),
    m_alias                 (alias),
    m_running               (running),
    pvQueue                 (nBuffers),
    l1Queue                 (pvQueue.size()),
    m_det                   (pvDetector),
    m_notifySocket          {&m_context, ZMQ_PUSH},
    m_nUpdates              (0),
    m_nMatch                (0),
    m_nEmpty                (0),
    m_nTooOld               (0),
    m_timeDiff              (0),
    m_latency               (0)
{
    // ZMQ socket for reporting errors
    m_notifySocket.connect({"tcp://" + m_para.collectionHost + ":" + std::to_string(CollectionApp::zmq_base_port + m_para.partition)});
}

int PvMonitor::getParams(std::string& fieldName, Name::DataType& xtcType, int& rank)
{
    std::unique_lock<std::mutex> lock(m_mutex);

    if (m_state == NotReady) {
        // Wait for PV to connect
        const std::chrono::seconds tmo(3);
        if (!m_condition.wait_for(lock, tmo, [this] { return m_state == Ready; })) {
            auto msg("PV "+name()+" hasn't connected");
            json jmsg = createAsyncWarnMsg(m_para.alias, msg);
            m_notifySocket.send(jmsg.dump());
            if (m_type == -1u || m_nelem == -1ul || m_rank == -1ul) {
                // Parameter(s) weren't defaulted in PV specs so can't Configure
                logging::error("Failed to get parameters for PV %s", name().c_str());
                return 1;
            }
            logging::warning("%s; using defaulted parameter values\n", msg.c_str(), name().c_str());
        }
    }

    fieldName = m_fieldName;
    xtcType   = xtype[m_type];
    rank      = m_rank;
    if (m_firstDimOverride && m_rank != 2)
    {
        rank = 2;                       // Override rank
        logging::warning("%s rank overridden from %zu to %zu\n",
                         name().c_str(), m_rank, rank);
    }

    m_payloadSize = m_nelem * Name::get_element_size(xtcType); // Doesn't include overhead
    if (m_payloadSize > m_bufferSize) {
        auto msg("PV "+name()+" size too big; see log");
        json jmsg = createAsyncErrMsg(m_para.alias, msg);
        m_notifySocket.send(jmsg.dump());
        logging::error("PV %s size (%zu) is too large to fit in buffer of size %zu; "
                       "increase pebbleBufSize", name().c_str(), m_payloadSize, m_bufferSize);
        return 1;
    }

    return 0;
}

void PvMonitor::startup()
{
    pvQueue.startup();
    l1Queue.startup();
}

void PvMonitor::shutdown()
{
    pvQueue.shutdown();
    l1Queue.shutdown();

    m_nUpdates = 0;
    m_nMatch   = 0;
    m_nEmpty   = 0;
    m_nTooOld  = 0;
    m_timeDiff = 0;
    m_latency  = 0;
}

void PvMonitor::onConnect()
{
    logging::debug("PV %s connected", name().c_str());

    if (m_state == NotReady) {
        std::lock_guard<std::mutex> lock(m_mutex);
        pvd::ScalarType type;
        size_t nelem;
        size_t rank;
        if (!this->Pds_Epics::PvMonitorBase::getParams(type, nelem, rank))  {
            if (m_type  == -1u)   m_type  = type;
            if (m_nelem == -1ul)  m_nelem = nelem;
            if (m_rank  == -1ul)  m_rank  = rank;
            if (type == m_type && nelem == m_nelem && rank == m_rank) {
                m_state = Ready;
            }
            else {
                logging::critical("PV's defaulted and introspected parameter(s) don't match: "
                                  "type %d vs %d, nelem %zu vs %zu, rank %zu vs %zu",
                                  m_type, type, m_nelem, nelem, m_rank, rank);
                abort();                // Crash so user can fix config file
            }
        }
        m_condition.notify_one();
    }

    if (m_para.verbose > 1) {           // Use -vv to get increased detail
        if (printStructure())
            logging::error("onConnect: printStructure() failed");
    }
}

void PvMonitor::onDisconnect()
{
    // This unfortunately seems not to get called for CA PVs
    m_state = NotReady;

    auto msg("PV "+ name() + " disconnected");
    logging::warning("%s", msg.c_str());
    json jmsg = createAsyncWarnMsg(m_para.alias, msg);
    m_notifySocket.send(jmsg.dump());
}

/*  There are several scenarios handled by the code below:
 *  - Normal running, when timeout() is not called:
 *    - for every L1 there is a PV update
 *    - The rate of L1s is greater than that of the PVs
 *    - The rate of L1s is lower than that of the PVs
 *  - The PV doesn't update and timeout() is called for every L1
 *  - The PV updates just when the timeout() routine is called:
 *    - updated() obtains the mutex before timeout()
 *    - timeout() obtains the mutex before updated()
 *  In each of these cases the l1Queue is to be drained.
 */
void PvMonitor::updated()
{
    // Queue updates only when Ready and in Running
    if ((m_state != Ready) || !m_running.load(std::memory_order_relaxed))
        return;

    // Extract the PV timestamp
    int64_t seconds;
    int32_t nanoseconds;
    getTimestampEpics(seconds, nanoseconds);
    TimeStamp timestamp(seconds, nanoseconds);

    ++m_nUpdates;
    m_latency = Eb::latency<us_t>(timestamp); // Grafana plots latency in us
    logging::debug("PV updated @        %u.%09u,      latency  %12ld ms  %s",
                   timestamp.seconds(), timestamp.nanoseconds(), m_latency/1000, name().c_str());

    while (l1Queue.wait_for_nonempty()) {     // Wait, with mutex released, for an L1 dgram
        // Protect against timeout() changing l1Queue
        std::unique_lock<std::mutex> lock(m_mutex);

        EbDgram* dgram;
        if (!l1Queue.peek(dgram))  break;  // timeout() emptied l1Queue before mutex was obtained

        //static uint64_t last_ts = 0;
        //uint64_t ts = timestamp.to_ns();
        //int64_t  dT = ts - last_ts;
        //printf("  PV:  %u.%09u, dT %9ld, ts %18lu, last %18lu\n", timestamp.seconds(), timestamp.nanoseconds(), dT, ts, last_ts);
        //if (dT > 0)  last_ts = ts;

        // Monitor event/PV timestamp difference for offsets
        m_timeDiff = dgram->time.to_ns() - timestamp.to_ns();

        int result = _compare(dgram->time, timestamp);

        logging::debug("L1:                 %u.%09u %c PV, L1 - PV: %12ld ns, "
                       "pid %014lx, svc %2d, L1 age %ld ms",
                       dgram->time.seconds(), dgram->time.nanoseconds(),
                       result == 0 ? '=' : (result < 0 ? '<' : '>'),
                       m_timeDiff, dgram->pulseId(), dgram->service(),
                       Eb::latency<ms_t>(dgram->time));

        if      (result == 0) { _tL1EqPv(dgram, timestamp);  break; } // Both L1 and PV consummed
        else if (result  < 0) { _tL1LtPv(dgram, timestamp); }         // L1 too old; retry with new L1
        else                  { _tL1GtPv(dgram, timestamp);  break; } // L1 too young; await PV update
    }
}

void PvMonitor::_event(EbDgram* dgram, const void* bufEnd)
{
    // Protect against multiple PVs updating dgram
    std::unique_lock<std::mutex> lock(m_commonMutex);

    NamesId     namesId(m_det.nodeId, PvDetector::RawNamesIndex + m_id);
    CreateData  cd     (dgram->xtc, bufEnd, m_det.namesLookup(), namesId);
    void*       data = cd.get_ptr();    // Fetch a pointer to the next part of contiguous memory
    Name&       nm   = cd.nameindex().names().get(RawDef::field);
    size_t      payloadSize = (char*)bufEnd - (char*)data;
    uint32_t    shape[MaxRank];
    // Write the data into the L1 Xtc for both scalars and arrays.  Scalars
    // are then (re)written in place by set_value() below.
    size_t      size = getData(data, payloadSize, shape);

    if (nm.rank()) {                    // Handle vectors and arrays, etc.
        if (size > payloadSize) {       // Check actual size vs available size
            logging::debug("Truncated: Buffer of size %zu is too small for payload of size %zu for %s\n",
                           payloadSize, size, name().c_str());
            dgram->xtc.damage.increase(Damage::Truncated);
        }
        if (m_firstDimOverride != 0) {
            shape[1] = shape[0] / m_firstDimOverride;
            shape[0] = m_firstDimOverride;
        }
        cd.set_array_shape(RawDef::field, shape); // Allocate the space after filling it
    }
    else {                              // Handle scalars
        switch (nm.type()) {
            case Name::INT8:      cd.set_value(RawDef::field, *static_cast<int8_t  *>(data));  break;
            case Name::INT16:     cd.set_value(RawDef::field, *static_cast<int16_t *>(data));  break;
            case Name::INT32:
            case Name::ENUMVAL:
            case Name::ENUMDICT:  cd.set_value(RawDef::field, *static_cast<int32_t *>(data));  break;
            case Name::INT64:     cd.set_value(RawDef::field, *static_cast<int64_t *>(data));  break;
            case Name::UINT8:     cd.set_value(RawDef::field, *static_cast<uint8_t *>(data));  break;
            case Name::UINT16:    cd.set_value(RawDef::field, *static_cast<uint16_t*>(data));  break;
            case Name::UINT32:    cd.set_value(RawDef::field, *static_cast<uint32_t*>(data));  break;
            case Name::UINT64:    cd.set_value(RawDef::field, *static_cast<uint64_t*>(data));  break;
            case Name::FLOAT:     cd.set_value(RawDef::field, *static_cast<float   *>(data));  break;
            case Name::DOUBLE:    cd.set_value(RawDef::field, *static_cast<double  *>(data));  break;
            default: {
                logging::critical("Unsupported scalar type %d for %s", nm.type(), nm.name());
                abort();
                break;
            }
        }
    }
}

void PvMonitor::_tL1EqPv(EbDgram* l1Dg, const TimeStamp& pvTs)
{
    const void* bufEnd = (char*)l1Dg + m_bufferSize;
    _event(l1Dg, bufEnd);

    ++m_nMatch;
    logging::debug("PV matches L1!!  L1 %u.%09u = PV %u.%09u  %s",
                   l1Dg->time.seconds(), l1Dg->time.nanoseconds(),
                   pvTs.seconds(),       pvTs.nanoseconds(),
                   name().c_str());

    EbDgram* dgram;
    l1Queue.try_pop(dgram);             // Actually consume the element
    pvQueue.push(l1Dg);                 // Forward dgram to collector
}

void PvMonitor::_tL1LtPv(EbDgram* l1Dg, const TimeStamp& pvTs)
{
  {
    // Protect against multiple PVs updating dgram
    std::unique_lock<std::mutex> lock(m_commonMutex);

    // Because L1Accpts show up in time order, we know that no older L1 will
    // show up to possibly match the PV's timestamp.  Thus, when the L1 is
    // older than the PV (t(PV) > t(L1)), mark it damaged and dismiss it.
    // Then go await another L1 and reattempt matching.
    l1Dg->xtc.damage.increase(Damage::MissingData);
  }

    ++m_nEmpty;
    logging::debug("PV too young!!   L1 %u.%09u < PV %u.%09u  %s",
                   l1Dg->time.seconds(), l1Dg->time.nanoseconds(),
                   pvTs.seconds(),       pvTs.nanoseconds(),
                   name().c_str());

    EbDgram* dgram;
    l1Queue.try_pop(dgram);             // Actually consume the element
    pvQueue.push(l1Dg);                 // Forward dgram to collector
}

void PvMonitor::_tL1GtPv(EbDgram* l1Dg, const TimeStamp& pvTs)
{
    // Because L1Accepts show up in time order, we know that no older L1 will
    // show up to match the PV's timestamp.  Thus, when the PV is older than
    // the L1 (t(PV) < t(L1)), the PV can be discarded and the L1 left on the
    // queue to perhaps be matched with an updated PV.
    ++m_nTooOld;
    logging::debug("PV too old!!     L1 %u.%09u > PV %u.%09u [0x%08x%04x.%05x > 0x%08x%04x.%05x]  %s",
                   l1Dg->time.seconds(), l1Dg->time.nanoseconds(),
                   pvTs.seconds(),       pvTs.nanoseconds(),
                   l1Dg->time.seconds(), (l1Dg->time.nanoseconds()>>16)&0xfffe, l1Dg->time.nanoseconds()&0x1ffff,
                   pvTs.seconds(),       (pvTs.nanoseconds()>>16)&0xfffe,       pvTs.nanoseconds()&0x1ffff,
                   name().c_str());
}

void PvMonitor::timeout(EbDgram* dgram)
{
    // Protect against updated() changing l1Queue
    std::unique_lock<std::mutex> lock(m_mutex);

    // Dequeue only when dg is the expected one
    EbDgram* dg;
    if (l1Queue.peek(dg) && (dg == dgram))  l1Queue.try_pop(dg);
}

// ---

Pgp::Pgp(const Parameters& para, MemPool& pool, Detector* det) :
    PgpReader(para, pool, std::min(MAX_RET_CNT_C, pool.dmaCount()), 32),
    m_det(det),
    m_available(0), m_current(0), m_nDmaRet(0)
{
    if (pool.setMaskBytes(para.laneMask, det->virtChan)) {
        logging::error("Failed to allocate lane/vc");
    }
}

EbDgram* Pgp::_handle(uint32_t& pebbleIndex)
{
    const TimingHeader* timingHeader = handle(m_det, m_current);
    if (!timingHeader)  return nullptr;

    uint32_t pgpIndex = timingHeader->evtCounter & (m_pool.nDmaBuffers() - 1);
    PGPEvent* event = &m_pool.pgpEvents[pgpIndex];
    // No need to check for a broken event since we don't get indices for those

    // make new dgram in the pebble
    // It must be an EbDgram in order to be able to send it to the MEB
    pebbleIndex = event->pebbleIndex;
    Src src = m_det->nodeId;
    EbDgram* dgram = new(m_pool.pebble[pebbleIndex]) EbDgram(*timingHeader, src, m_para.rogMask);

    // Collect indices of DMA buffers that can be recycled and reset event
    freeDma(event);

    return dgram;
}

EbDgram* Pgp::next(uint32_t& evtIndex)
{
    // get new buffers
    if (m_current == m_available) {
        m_current = 0;
        m_available = read();
        m_nDmaRet = m_available;
        if (m_available == 0) {
            return nullptr;
        }
    }

    EbDgram* dgram = _handle(evtIndex);
    m_current++;
    return dgram;
}

// ---

PvDetector::PvDetector(PvParameters& para, MemPoolCpu& pool) :
    XpmDetector(&para, &pool)
{
    virtChan = 0;

    const char* module_name = "psdaq.configdb.pvadetector_config";
    m_pyModule = PyImport_ImportModule(module_name);
    if (!m_pyModule) {
        PyErr_Print();
        abort();
    }
}

PvDetector::~PvDetector()
{
    if (m_pyModule) {
        Py_DECREF(m_pyModule);
    }
}

unsigned PvDetector::connect(const json& connectJson, const std::string& collectionId, std::string& msg)
{
    unsigned rc = 0;
    XpmDetector::connect(connectJson, collectionId);
    m_connectJson = connectJson.dump();

    // Check for a default first dimension specification
    uint32_t firstDimDef = 0;
    if (m_para->kwargs.find("firstdim") != m_para->kwargs.end()) {
        firstDimDef = std::stoul(m_para->kwargs["firstdim"]);
    }

    unsigned id = 0;
    for (const auto& pvSpec : static_cast<PvParameters*>(m_para)->pvSpecs) {
        // Parse the pvSpec string of the forms
        //   "[<alias>=][<provider>/]<PV name>[.<field>][,firstDim]"
        //   "[<alias>=][<provider>/]<PV name>[.<field>][<shape>][(<type>)]"
        try {
            std::string alias     = m_para->detName;
            std::string pvName    = pvSpec;
            std::string provider  = "pva";
            std::string field     = "value";
            uint32_t    firstDim  = firstDimDef;
            uint32_t    secondDim = 0;
            auto pos = pvName.find("=", 0);
            if (pos != std::string::npos) { // Parse alias
                alias  = pvName.substr(0, pos);
                pvName = pvName.substr(pos+1);
            }
            pos = pvName.find("/", 0);
            if (pos != std::string::npos) { // Parse provider
                provider = pvName.substr(0, pos);
                pvName   = pvName.substr(pos+1);
            }
            pos = pvName.find(",", 0);
            if (pos != std::string::npos) { // Parse firstDim value
                // Let '[dim1,dim2]' syntax take precedence
                if (pvName.find("[", 0) == std::string::npos) {
                    firstDim = std::stoul(pvName.substr(pos+1));
                    pvName   = pvName.substr(0, pos);
                }
            }
            pos = pvName.find(".", 0);
            if (pos != std::string::npos) { // Parse field name
                field  = pvName.substr(pos+1);
                pvName = pvName.substr(0, pos);
            }
            // Provided values will be clobbered when PV connects
            // I think this is fine since it means things are working
            // firstDim will still work as originally
            // PV shape (optionally) provided as [dim1,dim2]
            // Shape comes before type [shape](type)
            std::regex pattern("\\[(.*?)\\]");
            std::smatch matches;
            ssize_t rank = -1;
            size_t nelem = -1ul;
            if (std::regex_search(pvSpec, matches, pattern)) {
                // Cleanup pvName or field
                pos = pvName.find("[", 0);
                if (pos != std::string::npos)
                    pvName = pvName.substr(0, pos);
                else
                    field = field.substr(0, field.find("[",0));
                // Extract shape and rank
                auto dataShape = matches[1].str();
                pos = dataShape.find(",", 0);
                if (pos != std::string::npos) { // Rank 2
                    auto tmp = dataShape.substr(0,pos);
                    firstDim = std::stoul(tmp);
                    secondDim = std::stoul(dataShape.substr(pos+1));
                    rank = 2;
                    nelem = firstDim * secondDim;
                } else { // Rank 0/1
                    // Check if scalar or array
                    nelem = std::stoul(dataShape);
                    rank = nelem == 1 ? 0 : 1;
                    // firstDim should remain 0 or rank = 2 results
                }
            }
            // PV type (optionally) provided as (type)
            pattern = std::regex("\\((.*?)\\)");
            unsigned type = -1u;
            if (std::regex_search(pvSpec, matches, pattern)) {
                // Cleanup pvName or field
                pos = pvName.find("(", 0);
                if (pos != std::string::npos)
                    pvName = pvName.substr(0, pos);
                else
                    field = field.substr(0, field.find("(",0));
                if (matches[1].str().compare("bool") == 0)
                    type = pvd::pvBoolean;
                else if (matches[1].str().compare("byte") == 0)
                    type = pvd::pvByte;
                else if (matches[1].str().compare("short") == 0)
                    type = pvd::pvShort;
                else if (matches[1].str().compare("int") == 0)
                    type = pvd::pvInt;
                else if (matches[1].str().compare("long") == 0)
                    type = pvd::pvLong;
                else if (matches[1].str().compare("ubyte") == 0)
                    type = pvd::pvUByte;
                else if (matches[1].str().compare("ushort") == 0)
                    type = pvd::pvUShort;
                else if (matches[1].str().compare("uint") == 0)
                    type = pvd::pvUInt;
                else if (matches[1].str().compare("ulong") == 0)
                    type = pvd::pvULong;
                else if (matches[1].str().compare("float") == 0)
                    type = pvd::pvFloat;
                else if (matches[1].str().compare("double") == 0)
                    type = pvd::pvDouble;
                else if (matches[1].str().compare("string") == 0) {
                    type = pvd::pvString;
                    nelem = MAX_STRING_SIZE;
                }
                else {
                    throw std::string("Unrecognized type '" + matches[1].str() + "'");
                }
                // ...
            }
            std::string request = provider == "pva" ? "field(value,timeStamp,dimension)"
                                                    : "field(value,timeStamp)";
            if (field != "value" && field != "timeStamp" && (provider != "pva" || field != "dimension")) {
                pos = request.find(")", 0);
                if (pos  != std::string::npos) {
                    request = request.substr(0, pos) + "," + field + ")";
                }
            }

            logging::debug("For '%s', alias '%s', provider '%s', PV '%s', field '%s', "
                           "type %d, firstDim %u, nelem %zd, rank %zd, request '%s'",
                           pvSpec.c_str(), alias.c_str(), provider.c_str(), pvName.c_str(), field.c_str(),
                           type, firstDim, nelem, rank, request.c_str());
            auto pvMonitor = std::make_shared<PvMonitor>(*static_cast<PvParameters*>(m_para),
                                                         alias, pvName, provider, request, field,
                                                         id++, m_pool->nbuffers(), m_pool->pebble.bufferSize(),
                                                         type, nelem, rank, firstDim, m_running, *this);
            m_pvMonitors.push_back(pvMonitor);
        }
        catch(std::string& error) {
            logging::error("Failed to create PvMonitor for '%s': %s",
                           pvSpec.c_str(), error.c_str());
            m_pvMonitors.clear();
            msg = error;
            rc = 1;
        }
    }

    return rc;
}

unsigned PvDetector::disconnect()
{
    XpmDetector::shutdown();

    m_pvMonitors.clear();
    return 0;
}

unsigned PvDetector::configure(const std::string& config_alias, Xtc& xtc, const void* bufEnd)
{
    logging::info("PvDetector configure");

    if (XpmDetector::configure(config_alias, xtc, bufEnd))
        return 1;

    // Re-read the serial number at each Configure so that a detector swapped
    // since the last Configure is recorded correctly
    if (m_para->detType != "pv") {
        std::string serNo;
        std::string error = getSerialNumber(*static_cast<PvParameters*>(m_para), serNo);
        if (!error.empty()) {
            logging::critical("%s", error.c_str());
            return 1;
        }
        m_para->serNo = serNo;
    }

    for (auto& pvMonitor : m_pvMonitors) {
        // Set up the names for L1Accept data
        unsigned uvsn = m_para->kwargs.find("data_vsn") != m_para->kwargs.end() ? std::stoul(m_para->kwargs["data_vsn"],NULL,0) : 0x010000;
        AlgVersion& vsn = *reinterpret_cast<AlgVersion*>(&uvsn);
        logging::debug("AlgVersion %d.%d.%d",vsn.major(),vsn.minor(),vsn.micro());
        Alg     rawAlg("raw", vsn.major(), vsn.minor(), vsn.micro());
        NamesId rawNamesId(nodeId, RawNamesIndex + pvMonitor->id());
        Names&  rawNames = *new(xtc, bufEnd) Names(bufEnd,
                                                   pvMonitor->alias().c_str(), rawAlg,
                                                   m_para->detType.c_str(), m_para->serNo.c_str(), rawNamesId);
        std::string    fieldName;
        Name::DataType xtcType;
        int            rank;
        if (pvMonitor->getParams(fieldName, xtcType, rank)) {
            return 1;
        }

        RawDef rawDef(fieldName, xtcType, rank);
        rawNames.add(xtc, bufEnd, rawDef);
        m_namesLookup[rawNamesId] = NameIndex(rawNames);

        // Create configuration object -> Only works for one PV per executable currently
        if (m_para->detType != "pv") {
            PyObject* funcDict = pyCheckErr(PyModule_GetDict(m_pyModule));
            const char* funcName = "pvadetector_config";
            PyObject* configFunc = pyCheckErr(PyDict_GetItemString(funcDict, funcName));

            PyObject* pyjsoncfg = pyCheckErr(PyObject_CallFunction(configFunc,
                                                                   "sssi",
                                                                   m_connectJson.c_str(),
                                                                   config_alias.c_str(),
                                                                   m_para->detName.c_str(),
                                                                   m_para->detSegment));

            // pvadetector_config returns None if no retrieval from configdb
            if (pyjsoncfg != Py_None) {
                char* buffer = new char[m_para->maxTrSize];
                const void* end = buffer + m_para->maxTrSize;

                Xtc& jsonxtc = *new (buffer, end) Xtc(TypeId(TypeId::Parent, 0));
                NamesId cfgNamesId(nodeId, ConfigNamesIndex + pvMonitor->id());
                if (translateJson2Xtc(pyjsoncfg, jsonxtc, end, cfgNamesId)) {
                    return -1;
                }

                if (jsonxtc.extent > m_para->maxTrSize) {
                    logging::critical("Config JSON (%u) too large for buffer (%u)!",
                                      jsonxtc.extent, m_para->maxTrSize);
                    abort();
                }

                logging::info("Adding config object for PV detector %s", m_para->detName.c_str());
                auto jsonXtcPayload = xtc.alloc(jsonxtc.sizeofPayload(), bufEnd);
                memcpy(jsonXtcPayload, (const void*) jsonxtc.payload(), jsonxtc.sizeofPayload());
                delete[] buffer;
            } else {
                logging::info("No config object for PV detector %s", m_para->detName.c_str());
            }
            Py_DECREF(pyjsoncfg);
        }
    }

    // Set up the names for PvDetector informational data
    Alg     infoAlg("pvdetinfo", 1, 0, 0);
    NamesId infoNamesId(nodeId, InfoNamesIndex);
    Names&  infoNames = *new(xtc, bufEnd) Names(bufEnd,
                                                ("pvdetinfo_" + m_para->detName).c_str(), infoAlg,
                                                "pvdetinfo", "detnum1234", infoNamesId);
    InfoDef infoDef(m_para->detName);
    infoNames.add(xtc, bufEnd, infoDef);
    m_namesLookup[infoNamesId] = NameIndex(infoNames);

    // add dictionary of information for each epics detname above.
    // first name is required to be "keys".  keys and values
    // are delimited by ",".
    CreateData cd(xtc, bufEnd, m_namesLookup, infoNamesId);
    std::string str = "";
    for (auto& pvMonitor : m_pvMonitors)
        str = str + pvMonitor->alias() + ",";
    cd.set_string(InfoDef::keys,    str.substr(0, str.length()-1).c_str());
    str = "";
    for (auto& pvMonitor : m_pvMonitors)
        str = str + pvMonitor->name() + "\n";
    cd.set_string(InfoDef::detName, str.substr(0, str.length()-1).c_str());

    return 0;
}

unsigned PvDetector::unconfigure()
{
    m_namesLookup.clear();   // erase all elements

    return 0;
}

void PvDetector::enable()
{
    m_running = true;
}

void PvDetector::disable()
{
    m_running = false;
}

// ---

PvDrp::PvDrp(PvParameters& para, MemPoolCpu& pool, PvDetector& det, ZmqContext& context) :
    DrpBase    (para, pool, det, context),
    m_para     (para),
    m_det      (det),
    m_pgp      (para, pool, &det),
    m_evtQueue (pool.nbuffers()),
    m_terminate(false)
{
    // Set the TebReceiver we will use in the base class
    setTebReceiver(std::make_unique<TebReceiver>(m_para, *this));
}

std::string PvDrp::configure(const json& msg)
{
    std::string errorMsg = DrpBase::configure(msg);
    if (!errorMsg.empty()) {
        return errorMsg;
    }

    return std::string();
}

std::string PvDrp::startup(Xtc& xtc, const void* bufEnd)
{
    std::string errorMsg = DrpBase::startup(xtc, bufEnd);
    if (!errorMsg.empty()) {
        return errorMsg;
    }

    // Reset the queue
    m_evtQueue.startup();

    // Start the reader and collector threads
    m_readerThread    = std::thread{&PvDrp::_reader, this};
    m_collectorThread = std::thread(&PvDrp::_collector, this);

    return std::string();
}

unsigned PvDrp::unconfigure()
{
    DrpBase::unconfigure(); // TebContributor must be shut down before the worker

    m_terminate.store(true, std::memory_order_release);

    // Stop the reader and collector threads
    if (m_readerThread.joinable()) {
        m_readerThread.join();
        logging::info("PGPReader thread finished");
    }
    if (m_collectorThread.joinable()) {
        m_collectorThread.join();
        logging::info("Collector thread finished");
    }

    return 0;
}

int PvDrp::_setupMetrics(const std::shared_ptr<MetricExporter> exporter)
{
    std::map<std::string, std::string> labels{ {"instrument", m_para.instrument},
                                               {"partition", std::to_string(m_para.partition)},
                                               {"detname", m_para.detName},
                                               {"detseg", std::to_string(m_para.detSegment)},
                                               {"alias", m_para.alias} };
    m_nEvents = 0;
    exporter->add("drp_event_rate", labels, MetricType::Rate,
                  [&](){ return m_nEvents; });
    m_nUpdates = 0;
    exporter->add("drp_update_rate", labels, MetricType::Rate,
                  [&](){ uint64_t nUpdates = 0;
                         for (const auto& pvMonitor : m_det.pvMonitors())
                             nUpdates += pvMonitor->nUpdates();
                         m_nUpdates = nUpdates;
                         return m_nUpdates; });
    m_nMatch = 0;
    exporter->add("drp_match_count", labels, MetricType::Counter,
                  [&](){ uint64_t nMatch = 0;
                         for (const auto& pvMonitor : m_det.pvMonitors())
                             nMatch += pvMonitor->nMatch();
                         m_nMatch = nMatch;
                         return m_nMatch; });
    m_nEmpty = 0;
    exporter->add("drp_empty_count", labels, MetricType::Counter,
                  [&](){ uint64_t nEmpty = 0;
                         for (const auto& pvMonitor : m_det.pvMonitors())
                             nEmpty += pvMonitor->nEmpty();
                         m_nEmpty = nEmpty;
                         return m_nEmpty; });
    m_nTooOld = 0;
    exporter->add("drp_tooOld_count", labels, MetricType::Counter,
                  [&](){ uint64_t nTooOld = 0;
                         for (const auto& pvMonitor : m_det.pvMonitors())
                             nTooOld += pvMonitor->nTooOld();
                         m_nTooOld = nTooOld;
                         return m_nTooOld; });
    m_nTimedOut = 0;
    exporter->add("drp_timeout_count", labels, MetricType::Counter,
                  [&](){return m_nTimedOut;});
    m_age = 0;
    exporter->add("drp_event_age", labels, MetricType::Gauge,
                  [&](){return m_age * 1000;});  // Grafana plot is in us
    // @todo: Support multiple PVs
    exporter->add("drp_time_diff", labels, MetricType::Gauge,
                  [&](){ return m_det.pvMonitors()[0]->timeDiff(); });

    // The "workers" are the PvMonitors
    exporter->constant("drp_worker_queue_depth", labels, m_evtQueue.size()); // proxy
    exporter->add("drp_worker_input_queue", labels, MetricType::Gauge,
                  [&](){ return m_det.pvMonitors()[0]->l1Queue.guess_size(); });
    exporter->add("drp_worker_output_queue", labels, MetricType::Gauge,
                  [&](){ return m_det.pvMonitors()[0]->pvQueue.guess_size(); });

    exporter->add("drp_pv_latency", labels, MetricType::Gauge,
                  [&](){ return m_det.pvMonitors()[0]->latency(); });

    exporter->add("drp_num_dma_ret", labels, MetricType::Gauge,
                  [&](){ return m_pgp.nDmaRet(); });
    exporter->add("drp_pgp_byte_rate", labels, MetricType::Rate,
                  [&](){ return m_pgp.dmaBytes(); });
    exporter->add("drp_dma_size", labels, MetricType::Gauge,
                  [&](){ return m_pgp.dmaSize(); });
    exporter->add("drp_th_latency", labels, MetricType::Gauge,
                  [&](){ return m_pgp.latency(); });
    exporter->add("drp_num_dma_errors", labels, MetricType::Gauge,
                  [&](){ return m_pgp.nDmaErrors(); });
    exporter->add("drp_num_no_common_rog", labels, MetricType::Gauge,
                  [&](){ return m_pgp.nNoComRoG(); });
    exporter->add("drp_num_missing_rogs", labels, MetricType::Gauge,
                  [&](){ return m_pgp.nMissingRoGs(); });
    exporter->add("drp_num_th_error", labels, MetricType::Gauge,
                  [&](){ return m_pgp.nTmgHdrError(); });
    exporter->add("drp_num_pgp_jump", labels, MetricType::Gauge,
                  [&](){ return m_pgp.nPgpJumps(); });
    exporter->add("drp_num_no_tr_dgram", labels, MetricType::Gauge,
                  [&](){ return m_pgp.nNoTrDgrams(); });

    exporter->add("drp_num_pgp_in_user", labels, MetricType::Gauge,
                  [&](){ return m_pgp.nPgpInUser(); });
    exporter->add("drp_num_pgp_in_hw", labels, MetricType::Gauge,
                  [&](){ return m_pgp.nPgpInHw(); });
    exporter->add("drp_num_pgp_in_prehw", labels, MetricType::Gauge,
                  [&](){ return m_pgp.nPgpInPreHw(); });
    exporter->add("drp_num_pgp_in_rx", labels, MetricType::Gauge,
                  [&](){ return m_pgp.nPgpInRx(); });

    return 0;
}

void PvDrp::_reader()
{
    m_terminate.store(false, std::memory_order_release);

    logging::info("PGPReader thread is starting with process ID %lu", syscall(SYS_gettid));
    if (prctl(PR_SET_NAME, "drp/Reader", 0, 0, 0) == -1) {
        perror("prctl");
    }
    Pds::pinHotThread("Reader");

    // If triggers had been left running, they will have been stopped during Allocate
    // Flush anything that accumulated
    m_pgp.flush();

    // Reset counters to avoid 'jumping' errors on reconfigures
    pool.resetCounters();
    m_pgp.resetEventCounter();

    // (Re)initialize the queues
    for (auto& pvMonitor : m_det.pvMonitors()) {
        pvMonitor->startup();
    }

    // Set up monitoring
    auto exporter = std::make_shared<MetricExporter>();
    if (exposer()) {
        exposer()->RegisterCollectable(exporter);

        if (_setupMetrics(exporter))  return;
    }

    while (true) {
        if (m_terminate.load(std::memory_order_relaxed)) [[unlikely]] {
            break;
        }

        uint32_t index;
        EbDgram* dgram = m_pgp.next(index);
        if (dgram) {
            m_nEvents++;

            // Pass all events to the Collector to maintain time order
            m_evtQueue.push({index, fast_monotonic_clock::now(CLOCK_MONOTONIC_COARSE)});

            // Pass L1s to the PV monitors to add PV data
            if (dgram->service() == TransitionId::L1Accept) {
                for (auto& pvMonitor : m_det.pvMonitors()) {
                    pvMonitor->l1Queue.push(dgram);
                }
            }
        }
    }

    // Flush the PGP Reader buffers
    m_pgp.flush();

    for (auto& pvMonitor : m_det.pvMonitors()) {
      pvMonitor->shutdown();
    }
    m_evtQueue.shutdown();

    if (exposer())  exporter.reset();

    logging::info("PGPReader is exiting");
}

void PvDrp::_collector()
{
    logging::info("Collector is starting with process ID %lu", syscall(SYS_gettid));
    if (prctl(PR_SET_NAME, "drp/Collector", 0, 0, 0) == -1) {
        perror("prctl");
    }
    Pds::pinHotThread("Collector");

    const ms_t tmo{ m_para.kwargs.find("match_tmo_ms") != m_para.kwargs.end() ?
                    std::stoul(m_para.kwargs.at("match_tmo_ms"))              :
                    1500 };

    struct it_t it;
    bool rc = m_evtQueue.pop(it);
    while (rc) {
        auto evtDg = (EbDgram*)pool.pebble[it.index];
        TransitionId::Value transitionId = evtDg->service();
        logging::debug("PvDrp      saw %12s @ %u.%09u (%014lx)",
                       TransitionId::name(transitionId),
                       evtDg->time.seconds(), evtDg->time.nanoseconds(),
                       evtDg->pulseId());
        if (transitionId == TransitionId::L1Accept) {
            // Time out events based on age measured using a local clock
            // to avoid skew-related false time outs
            bool timedOut{false};
            for (auto& pvMonitor: m_det.pvMonitors()) {
                // Recomputed per PV so that one event's total wait is bounded by tmo
                auto dt{fast_monotonic_clock::now(CLOCK_MONOTONIC_COARSE) - it.t0};
                ms_t age{std::chrono::duration_cast<ms_t>(dt)};
                EbDgram* pvDg{nullptr};
                if (age < tmo) [[likely]] // Not yet timed out and not terminating
                    pvMonitor->pvQueue.popW(pvDg, (tmo-age).count());
                else         [[unlikely]] // Sample when timed out or terminating
                    pvMonitor->pvQueue.try_pop(pvDg);
                if (!pvDg)  [[unlikely]] {
                    logging::debug("PV    timed out!!             %s", pvMonitor->name().c_str());
                    pvMonitor->timeout(evtDg); // Attempt to remove evtDg from updated()'s input queue
                    timedOut = true;
                }
                else if (pvDg != evtDg) [[unlikely]] {
                    // pvDg is likely the late arrival of a previously timed out
                    //   evtDg.  In this case it has been recognized and can
                    //   thus be ignored.  Its pebble buffer may already have
                    //   been deallocated.  Even so, it is safe to examine its
                    //   contents as it is nominally a valid buffer, but it may
                    //   have been reallocated and have updated contents.
                    logging::debug("Dgram mismatch for %s: got TimeStamp %u.%09u, expected %u.%09u",
                                   pvMonitor->name().c_str(),
                                   pvDg->time.seconds(),  pvDg->time.nanoseconds(),
                                   evtDg->time.seconds(), evtDg->time.nanoseconds());
                }
            }
            // Monitor event age, including all PV waits, for timeout issues
            auto dt{fast_monotonic_clock::now(CLOCK_MONOTONIC_COARSE) - it.t0};
            ms_t age{std::chrono::duration_cast<ms_t>(dt)};
            m_age = age.count();
            if (timedOut) [[unlikely]] {
                logging::debug("Event timed out!! "
                               "          @ %u.%09u [0x%08x%04x.%05x], latency %ld ms, age %ld ms",
                               evtDg->time.seconds(),  evtDg->time.nanoseconds(),
                               evtDg->time.seconds(), (evtDg->time.nanoseconds()>>16)&0xfffe, evtDg->time.nanoseconds()&0x1ffff,
                               Eb::latency<ms_t>(evtDg->time), age.count());
                evtDg->xtc.damage.increase(Damage::TimedOut);
                ++m_nTimedOut;
            }
        }
        else {
            // Find the transition dgram in the pool
            EbDgram* trDg = pool.transitionDgrams[it.index];
            if (trDg)                   // nullptr can happen during shutdown
                _handleTransition(*evtDg, *trDg);
        }

        // Prepare trigger input data based on the event and send it to the TEB
        // Must be from the same thread in which batches are timed out
        _sendToTeb(*evtDg, it.index);

        // Time out batches for the TEB
        // Must be from the same thread in which they are processed (_sendToTeb())
        while (!m_evtQueue.try_pop(it)) {     // Poll
            if (tebContributor().timeout()) { // After batch is timed out
                rc = m_evtQueue.popW(it);     // pend
                break;
            }
        }
    }
    logging::info("Collector is exiting");
}

void PvDrp::_handleTransition(EbDgram& evtDg, EbDgram& trDg)
{
    // Initialize the transition dgram's header
    trDg = evtDg;

    TransitionId::Value transitionId = trDg.service();
    if (transitionId != TransitionId::SlowUpdate) {
        // copy the temporary xtc created on phase 1 of the transition
        // into the real location
        Xtc& trXtc = m_det.transitionXtc();
        trDg.xtc = trXtc; // Preserve header info, but allocate to check fit
        const void* bufEnd = (char*)&trDg + m_para.maxTrSize;
        auto payload = trDg.xtc.alloc(trXtc.sizeofPayload(), bufEnd);
        memcpy(payload, (const void*)trXtc.payload(), trXtc.sizeofPayload());

        // Enable/disable PV updates
        if (transitionId == TransitionId::Enable) {
            m_det.enable();
        }
        else if (transitionId == TransitionId::Disable) {
            m_det.disable();
        }
    }
}

void PvDrp::_sendToTeb(const EbDgram& dgram, uint32_t index)
{
    // Make sure the datagram didn't get too big
    const size_t size = sizeof(dgram) + dgram.xtc.sizeofPayload();
    const size_t maxSize = (dgram.service() == TransitionId::L1Accept)
                         ? pool.pebble.bufferSize()
                         : m_para.maxTrSize;
    if (size > maxSize) {
        logging::critical("%s Dgram of size %zd overflowed buffer of size %zd", TransitionId::name(dgram.service()), size, maxSize);
        throw "Dgram overflowed buffer";
    }

    // Prepare trigger input data for the TEB
    auto l3InpBuf = tebContributor().fetch(index);
    EbDgram* l3InpDg = new(l3InpBuf) EbDgram(dgram);
    if (l3InpDg->isEvent()) {
        auto trgPrimitive = triggerPrimitive();
        if (trgPrimitive) { // else this DRP doesn't provide input
            const void* bufEnd = (char*)l3InpDg + sizeof(*l3InpDg) + trgPrimitive->size();
            trgPrimitive->event(pool, index, dgram.xtc, l3InpDg->xtc, bufEnd); // Produce
        }
    }

    // Send the trigger input data to the TEB
    tebContributor().process(l3InpDg);
}

// ---

PvApp::PvApp(PvParameters& para) :
    CollectionApp(para.collectionHost, para.partition, "drp", para.alias, para.device),
    m_para       (para),
    m_pool       (para),
    m_unconfigure(false)
{
    Py_Initialize();                    // for use by configuration

    m_det = std::make_unique<PvDetector>(m_para, m_pool);
    m_drp = std::make_unique<PvDrp>(para, m_pool, *m_det, context());

    logging::info("Ready for transitions");
}

PvApp::~PvApp()
{
    // Try to take things down gracefully when an exception takes us off the
    // normal path so that the most chance is given for prints to show up
    handleReset(json({}));

    stopPyrogueRoots();
    Py_Finalize();                      // for use by configuration
}

void PvApp::_disconnect()
{
    if (m_drp)
        m_drp->disconnect();
    if (m_det)
        m_det->disconnect();
}

void PvApp::_unconfigure()
{
    if (m_drp) {
        m_drp->pool.shutdown();         // Release Tr buffer pool
        m_drp->unconfigure();
    }
    if (m_det)
        m_det->unconfigure();
    m_unconfigure = false;
}

std::string PvApp::_endrun(const json& phase1Info)
{
    std::string errorMsg = m_drp->endrun(phase1Info);
    if (!errorMsg.empty()) {
        logging::error("%s", errorMsg.c_str());
    }
    return errorMsg;
}

json PvApp::connectionInfo(const json& msg)
{
    std::string ip = m_para.kwargs.find("ep_domain") != m_para.kwargs.end()
                   ? getNicIp(m_para.kwargs["ep_domain"])
                   : getNicIp(m_para.kwargs["forceEnet"] == "yes");
    logging::debug("nic ip  %s", ip.c_str());
    json body = {{"connect_info", {{"nic_ip", ip}}}};
    json info = static_cast<Detector&>(*m_det).connectionInfo(msg);
    body["connect_info"].update(info);
    json bufInfo = m_drp->connectionInfo(ip);
    body["connect_info"].update(bufInfo);
    return body;
}

void PvApp::connectionShutdown()
{
    static_cast<Detector&>(*m_det).connectionShutdown();
    m_drp->shutdown();
}

void PvApp::_error(const std::string& which, const json& msg, const std::string& errorMsg)
{
    json body({});
    body["err_info"] = errorMsg;
    json answer = createMsg(which, msg["header"]["msg_id"], getId(), body);
    reply(answer);
}

void PvApp::handleConnect(const json& msg)
{
    m_lastKey = msg["header"]["key"];

    std::string errorMsg = m_drp->connect(msg, getId());
    if (!errorMsg.empty()) {
        logging::error(("DrpBase::connect: " + errorMsg).c_str());
        _error("connect", msg, errorMsg);
        return;
    }

    m_det->nodeId = m_drp->nodeId();
    unsigned rc = m_det->connect(msg, std::to_string(getId()), errorMsg);
    if (!errorMsg.empty()) {
        if (!rc) {
            logging::warning(("PvDetector::connect: " + errorMsg).c_str());
            json warning = createAsyncWarnMsg(m_para.alias, errorMsg);
            reply(warning);
        }
        else {
            logging::error(("PvDetector::connect: " + errorMsg).c_str());
            _error("connect", msg, errorMsg);
            return;
        }
    }

    json body({});
    json answer = createMsg("connect", msg["header"]["msg_id"], getId(), body);
    reply(answer);
}

void PvApp::handleDisconnect(const json& msg)
{
    // Carry out the queued Unconfigure, if there was one
    if (m_unconfigure) {
        _unconfigure();
    }

    _disconnect();

    json body({});
    reply(createMsg("disconnect", msg["header"]["msg_id"], getId(), body));
}

void PvApp::handlePhase1(const json& msg)
{
    std::string key = msg["header"]["key"];
    logging::debug("handlePhase1 for %s in PvDetectorApp", key.c_str());

    Xtc& xtc = m_det->transitionXtc();
    xtc = {{TypeId::Parent, 0}, {m_det->nodeId}};
    auto bufEnd = m_det->trXtcBufEnd();

    json phase1Info{ "" };
    if (msg.find("body") != msg.end()) {
        if (msg["body"].find("phase1Info") != msg["body"].end()) {
            phase1Info = msg["body"]["phase1Info"];
        }
    }

    json body({});

    if (key == "configure") {
        // Unconfigure if previous transition was Unconfigure and when Configure is being retried
        if (m_unconfigure || (m_lastKey == key)) {
            _unconfigure();
        }

        // Configure the DRP first
        std::string errorMsg = m_drp->configure(msg);
        if (!errorMsg.empty()) {
            errorMsg = "Phase 1 error: " + errorMsg;
            body["err_info"] = errorMsg;
            logging::error("%s", errorMsg.c_str());
        }
        else {
            // Next, configure the detector
            std::string config_alias = msg["body"]["config_alias"];
            unsigned error = m_det->configure(config_alias, xtc, bufEnd);
            if (error) {
                std::string errorMsg = "Phase 1 error in Detector::configure()";
                body["err_info"] = errorMsg;
                logging::error("%s", errorMsg.c_str());
            }
            else {
                // Finally, do any remaining configuration and start up the DRP processes
                std::string errorMsg = m_drp->startup(xtc, bufEnd);
                if (!errorMsg.empty()) {
                    errorMsg = "Phase 1 error: " + errorMsg;
                    body["err_info"] = errorMsg;
                    logging::error("%s", errorMsg.c_str());
                }
                else {
                    m_drp->runInfoSupport(xtc, bufEnd, m_det->namesLookup());
                    m_drp->chunkInfoSupport(xtc, bufEnd, m_det->namesLookup());
                }
            }
        }
    }
    else if (key == "unconfigure") {
        // "Queue" unconfiguration until after phase 2 has completed
        m_unconfigure = true;
    }
    else if (key == "beginrun") {
        // Clean up when BeginRun is being retried
        if (m_lastKey == key) {
            _endrun(phase1Info);        // Ignore possible error
        }

        // The serial number recorded at Configure must still be valid: a
        // detector swapped since then requires a new Configure
        std::string errorMsg;
        if (m_para.detType != "pv") {
            std::string serNo;
            errorMsg = getSerialNumber(m_para, serNo);
            if (errorMsg.empty() && serNo != m_para.serNo) {
                errorMsg = "Serial number changed from '" + m_para.serNo + "' at Configure to '" +
                           serNo + "': Configure again";
            }
        }

        RunInfo runInfo;
        if (errorMsg.empty()) {
            errorMsg = m_drp->beginrun(phase1Info, runInfo);
        }
        if (!errorMsg.empty()) {
            body["err_info"] = "Phase 1 error: " + errorMsg;
            logging::error("%s", errorMsg.c_str());
        }
        else {
            m_drp->runInfoData(xtc, bufEnd, m_det->namesLookup(), runInfo);
        }
    }
    else if (key == "endrun") {
        std::string errorMsg = _endrun(phase1Info);
        if (!errorMsg.empty()) {
            body["err_info"] = "Phase 1 error:" + errorMsg;
        }
    }
    else if (key == "enable") {
        bool chunkRequest;
        ChunkInfo chunkInfo;
        std::string errorMsg = m_drp->enable(phase1Info, chunkRequest, chunkInfo);
        if (!errorMsg.empty()) {
            body["err_info"] = errorMsg;
            logging::error("%s", errorMsg.c_str());
        } else if (chunkRequest) {
            logging::debug("handlePhase1 enable found chunkRequest");
            m_drp->chunkInfoData(xtc, bufEnd, m_det->namesLookup(), chunkInfo);
        }
        unsigned error = static_cast<Detector&>(*m_det).enable(xtc, bufEnd, phase1Info);
        if (error) {
            std::string errorMsg = "Phase 1 error in Detector::enable()";
            body["err_info"] = errorMsg;
            logging::error("%s", errorMsg.c_str());
        }
        logging::debug("handlePhase1 enable complete");
    }
    m_lastKey = key;

    json answer = createMsg(key, msg["header"]["msg_id"], getId(), body);
    reply(answer);
}

void PvApp::handleReset(const json& msg)
{
    unsubscribePartition();    // ZMQ_UNSUBSCRIBE
    _unconfigure();
    _disconnect();
    connectionShutdown();
}

} // namespace Drp


int main(int argc, char* argv[])
{
    Drp::PvParameters para;
    std::string kwargs_str;
    std::string filename;
    int c;
    while((c = getopt(argc, argv, "p:o:l:D:S:C:d:u:k:P:M:01f:v")) != EOF) {
        switch(c) {
            case 'p':
                para.partition = std::stoi(optarg);
                break;
            case 'o':
                para.outputDir = optarg;
                break;
            case 'l':
                para.laneMask = std::stoul(optarg, nullptr, 16);
                break;
            case 'D':
                para.detType = optarg;  // Defaults to 'pv'
                break;
            case 'S':                   // Used when -k prefix=<PFX> isn't given
                para.serNoArg = optarg;
                para.serNo    = optarg;
                break;
            case 'u':
                para.alias = optarg;
                break;
            case 'C':
                para.collectionHost = optarg;
                break;
            case 'd':
                para.device = optarg;
                break;
            case 'k':
                kwargs_str = kwargs_str.empty()
                           ? optarg
                           : kwargs_str + "," + optarg;
                break;
            case 'P':
                para.instrument = optarg;
                break;
            case 'M':
                para.prometheusDir = optarg;
                break;
            //  Indicate level of timestamp matching (ugh)
            case '0':                   // All timestamps match
                tsMatchDegree = 0;
                break;
            case '1':                   // "Fuzzy" matching
                fprintf(stderr, "Option -1 is disabled\n");  exit(EXIT_FAILURE);
                tsMatchDegree = 1;
                break;
            case 'f':
                filename = optarg;
                break;
            case 'v':
                ++para.verbose;
                break;
            default:
                return 1;
        }
    }

    switch (para.verbose) {
        case 0:  logging::init(para.instrument.c_str(), LOG_INFO);   break;
        default: logging::init(para.instrument.c_str(), LOG_DEBUG);  break;
    }
    logging::info("logging configured");
    if (para.instrument.empty()) {
        logging::warning("-P: instrument name is missing");
    }
    // Check required parameters
    if (para.partition == unsigned(-1)) {
        logging::critical("-p: partition is mandatory");
        return 1;
    }
    if (para.device.empty()) {
        logging::critical("-d: device is mandatory");
        return 1;
    }
    if (para.alias.empty()) {
        logging::critical("-u: alias is mandatory");
        return 1;
    }

    // Only one lane is supported by this DRP
    if (std::bitset<PGP_MAX_LANES>(para.laneMask).count() != 1) {
        logging::critical("-l: lane mask must have only 1 bit set");
        return 1;
    }

    // Allow detType to be overridden, but generally, psana will expect 'pv'
    if (para.detType.empty()) {
      para.detType = "pv";
    }

    // Alias must be of form <detName>_<detSegment>
    size_t found = para.alias.rfind('_');
    if ((found == std::string::npos) || !isdigit(para.alias.back())) {
        logging::critical("-u: alias must have _N suffix");
        return 1;
    }
    para.detName = para.alias.substr(0, found);
    para.detSegment = std::stoi(para.alias.substr(found+1, para.alias.size()));

    // Read PVs from a file, if specified
    unsigned nPVs = 0;
    if (!filename.empty()) {
        unsigned lineNo = 0;
        std::ifstream pvFile(filename.c_str());
        if (!pvFile) {
            logging::critical("Failed to open file %s", filename.c_str());
            return 1;
        }
        logging::debug("Processing file %s", filename.c_str());
        while (!pvFile.eof()) {
            std::string line;
            std::getline(pvFile, line);
            ++lineNo;

            // Remove whitespaces
            std::string pvSpec = psalg::strip(line);

            // Skip blank and commented out lines
            if (pvSpec.size() == 0 || pvSpec[0] == '#')  continue;

            // Remove trailing comments
            pvSpec = pvSpec.substr(0, pvSpec.find("#", 0));

            logging::debug("line %u, PV spec: '%s'\n", lineNo, pvSpec.c_str());

            para.pvSpecs.push_back({pvSpec});
            ++nPVs;
        }
    }
    // Also read PVs from the command line
    while (optind < argc) {
        para.pvSpecs.push_back({argv[optind++]});
        ++nPVs;
    }
    if (para.pvSpecs.empty()) {
        // Provider is "pva" (default) or "ca"
        logging::critical("At least one PV is required");
        return 1;
    }
    if (nPVs > 64) { // Limit is set by the number of bits in contract/remaining variables
        logging::critical("Found %u PVs when max supported is %u", nPVs, 64);
        return 1;
    }

    // Report an uncaught exception from any thread, not just its type name
    initExceptionReporting(para.alias);

    // Set up signal handler
    initShutdownSignals(para.alias);

    para.maxTrSize = 256 * 1024;
    // Outside the try, so an exception is logged before the app's teardown runs
    std::unique_ptr<Drp::PvApp> app;
    try {
        get_kwargs(kwargs_str, para.kwargs);
        for (const auto& kwargs : para.kwargs) {
            if (kwargs.first == "forceEnet")      continue;
            if (kwargs.first == "ep_fabric")      continue;
            if (kwargs.first == "ep_domain")      continue;
            if (kwargs.first == "ep_provider")    continue;
            if (kwargs.first == "eb_slot_check")  continue;
            if (kwargs.first == "sim_length")     continue;  // XpmDetector
            if (kwargs.first == "timebase")       continue;  // XpmDetector
            if (kwargs.first == "pebbleBufSize")  continue;  // DrpBase
            if (kwargs.first == "pebbleBufCount") continue;  // DrpBase
            if (kwargs.first == "batching")       continue;  // DrpBase
            if (kwargs.first == "directIO")       continue;  // DrpBase
            if (kwargs.first == "pva_addr")       continue;  // DrpBase
            if (kwargs.first == "pinThreads")     continue;
            if (kwargs.first == "firstdim")       continue;
            if (kwargs.first == "match_tmo_ms")   continue;
            if (kwargs.first == "data_vsn")       continue;
            if (kwargs.first == "prefix")         continue;  // EPICS prefix for SerialNumber_RBV
            logging::critical("Unrecognized kwarg '%s=%s'\n",
                              kwargs.first.c_str(), kwargs.second.c_str());
            return 1;
        }

        // For non-default detector types (-D), check at startup that the serial
        // number can be obtained.  It is read again at each Configure and
        // checked at BeginRun.
        if (para.detType != "pv") {
            std::string serNo;
            std::string error = Drp::getSerialNumber(para, serNo);
            if (!error.empty()) {
                logging::critical("%s", error.c_str());
                return 1;
            }
            para.serNo = serNo;
        }

        // Before any thread that pins itself is created
        Pds::setThreadPinning(para.kwargs, 3, 0);

        app = std::make_unique<Drp::PvApp>(para);
        app->run();
        return 0;
    }
    catch (std::exception& e)  { logging::critical("%s", e.what()); }
    catch (std::string& e)     { logging::critical("%s", e.c_str()); }
    catch (char const* e)      { logging::critical("%s", e); }
    catch (...)                { logging::critical("Default exception"); }
    return EXIT_FAILURE;
}
