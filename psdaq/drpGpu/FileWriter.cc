#include "FileWriter.hh"

#include "gpuUtils.hh"
#include "psalg/utils/SysLog.hh"

#include <fcntl.h>
#include <assert.h>
#include <string.h>
#include <unistd.h>
#include <chrono>
#include <sys/prctl.h>
#include <sys/syscall.h>

using logging = psalg::SysLog;
using namespace XtcData;
using namespace Drp;
using namespace Drp::Gpu;


// For dealing with the errors in cuFile structs
static
int checkError(CUfileError_t status, const char* const func, const char* const file,
               const int line, const bool crash, const char* const msg)
{
  if (IS_CUFILE_ERR(status.err)) {
    if (IS_CUDA_ERR(status)) {
      checkError(status.cu_err, func, file, line, crash, msg);
    } else {
      logging::error("%s:%d:  %s (%i): '%s' %s",
                     file, line, "cuFile error", status.err, CUFILE_ERRSTR(status.err), msg);
      if (crash)  abort();
    }
    return -1;
  }
  return checkError(status.cu_err, func, file, line, crash, msg);
}


GdsFileWriter::GdsFileWriter(size_t bufferSize, bool dio) :
  FileWriter       (),
  m_stream         (0),
  m_batch_starttime(0, 0),
  m_buffer_d       (nullptr),
  m_fileOffset     (0),
  m_bufferSize     (bufferSize),
  m_fd             (-1),
  m_dio            (dio),
  m_count          (0)
{
  if (bufferSize & (bufferSize - 1)) {
    logging::critical("cuFile buffer size must be a power of 2; got %zu\n", bufferSize);
    exit(EXIT_FAILURE);
  }

  if (chkError(cuFileDriverOpen())) {
    logging::critical("Error opening cuFile driver");
    exit(EXIT_FAILURE);
  }

  CUfileDrvProps_t devProps;
  if (chkError(cuFileDriverGetProperties(&devProps))) {
    logging::error("Cannot read cuFile capabilities.");
    return;
  }
  auto maxPinned = size_t(devProps.max_device_pinned_mem_size) * 1024; // cuFile reports KB
  if (m_bufferSize > maxPinned) {
    logging::warning("cuFile Buffer size is limited to max_device_pinned_mem_size %zu B; request was %zu",
                     maxPinned, m_bufferSize);
    m_bufferSize = maxPinned;
  }

  if (chkError(cudaMalloc(&m_buffer_d, m_bufferSize))) {
    logging::error("Failed to allocate GPU buffer of size %zu", m_bufferSize);
    m_buffer_d = nullptr;
  }
  logging::debug("GdsFileWriter: cuFile buffer: %p, size %zu\n", m_buffer_d, m_bufferSize);

  // Pin once, here, not per file: (de)registration needs an idle device, which the
  // self-relaunching Reader graphs deny from startup() until Unconfigure.
  if (m_buffer_d && m_bufferSize) {
    if (chkError(cuFileBufRegister(m_buffer_d, m_bufferSize, 0))) {
      logging::error("Failed to register GPU buffer %p, size %zu with cuFile",
                     m_buffer_d, m_bufferSize);
    }
  }
}

GdsFileWriter::~GdsFileWriter()
{
  close();

  if (m_buffer_d) {
    if (m_bufferSize) {
      if (chkError(cuFileBufDeregister(m_buffer_d))) {
        logging::error("Failed to deregister GPU buffer at %p with cuFile", m_buffer_d);
      }
    }

    chkError(cudaFree(m_buffer_d));
    m_buffer_d = nullptr;
  }

  if (chkError(cuFileDriverClose())) {
    logging::critical("Error closing cuFile driver");
    exit(EXIT_FAILURE);
  }
}

// This must be called from the thread doing the file writing
int GdsFileWriter::registerStream(cudaStream_t stream)
{
  m_stream = stream;

  // Write sizes will generally not be 4K aligned, but
  // all inputs are known at submission time
  if (chkError(cuFileStreamRegister(m_stream,  0x7))) {
    logging::error("cuFile unable to register CUstream");
    return -1;
  }
  return 0;
}

int GdsFileWriter::deregisterStream(cudaStream_t stream)
{
  int rc{0};

  if (m_stream) {
    if (m_fd >= 0 && m_count)  _flush(); // The copies need the stream

    if (chkError(cuFileStreamDeregister(m_stream))) {
      logging::error("cuFile unable to deregister CUstream");
      rc = -1;
    }
    m_stream = 0;
  }
  return rc;
}

void GdsFileWriter::dumpProperties()
{
  CUfileDrvProps_t devProps;
  if (chkError(cuFileDriverGetProperties(&devProps))) {
    logging::error("Cannot read cuFile capabilities.");
    return;
  }

  logging::info("cuFile properties:");
  logging::info("   Major version:            %u",   devProps.nvfs.major_version);
  logging::info("   Minor version:            %u",   devProps.nvfs.minor_version);
  logging::info("   Poll thresh size:         %zu",  devProps.nvfs.poll_thresh_size);
  logging::info("   Max dir. IO size:         %zu",  devProps.nvfs.max_direct_io_size);
  logging::info("   Driver status flags:    0x%03x", devProps.nvfs.dstatusflags);
  logging::info("     Lustre supported:       %s",   devProps.nvfs.dstatusflags & (1 << CU_FILE_LUSTRE_SUPPORTED)    ? "Yes"     : "No");
  logging::info("     Wekafs supported:       %s",   devProps.nvfs.dstatusflags & (1 << CU_FILE_WEKAFS_SUPPORTED)    ? "Yes"     : "No");
  logging::info("     NFS supported:          %s",   devProps.nvfs.dstatusflags & (1 << CU_FILE_NFS_SUPPORTED)       ? "Yes"     : "No");
  logging::info("     NVMe supported:         %s",   devProps.nvfs.dstatusflags & (1 << CU_FILE_NVME_SUPPORTED)      ? "Yes"     : "No");
  logging::info("   Driver control flags:   0x%02x", devProps.nvfs.dcontrolflags);
  logging::info("     Use poll mode:          %s",   devProps.nvfs.dcontrolflags & (1 << CU_FILE_USE_POLL_MODE)      ? "True"    : "False");
  logging::info("     Allow compat mode:      %s",   devProps.nvfs.dcontrolflags & (1 << CU_FILE_ALLOW_COMPAT_MODE)  ? "Enabled" : "Disabled");

  logging::info("   Feature flags:          0x%02x", devProps.fflags);
  logging::info("     Streams supported:      %s",   devProps.fflags & (1 << CU_FILE_STREAMS_SUPPORTED)     ? "Yes" : "No");
  logging::info("     Batch IO supported:     %s",   devProps.fflags & (1 << CU_FILE_BATCH_IO_SUPPORTED)    ? "Yes" : "No");
  logging::info("     Dyn. routing supported: %s",   devProps.fflags & (1 << CU_FILE_DYN_ROUTING_SUPPORTED) ? "Yes" : "No");
  logging::info("     Parallel IO supported:  %s",   devProps.fflags & (1 << CU_FILE_PARALLEL_IO_SUPPORTED) ? "Yes" : "No");
  logging::info("   Max device cache size:    %u",   devProps.max_device_cache_size);
  logging::info("   Per buffer cache size:    %u",   devProps.per_buffer_cache_size);
  logging::info("   Max pinned memory size:   %u",   devProps.max_device_pinned_mem_size);
  logging::info("   Max batch IO size:        %u",   devProps.max_batch_io_size);
  logging::info("   Max batch IO timeout ms:  %u",   devProps.max_batch_io_timeout_msecs);
}

int GdsFileWriter::open(const std::string& fileName)
{
  int rc;

  if (m_fd >= 0) {
    logging::warning("open() closed an already open file");
    close();
  }

  dumpProperties();

  // Open the file
  auto oFlags = O_CREAT | O_WRONLY | O_TRUNC;
  if (m_dio)  oFlags |= O_DIRECT;
  logging::debug("Opening %s with direct I/O %s", fileName.c_str(), m_dio ? "on" : "off");
  rc = ::open(fileName.c_str(), oFlags, S_IRUSR | S_IWUSR | S_IRGRP); // W is required
  if (rc == -1) {
    // %m will be replaced by the string strerror(errno)
    logging::error("Error creating file %s: %m", fileName.c_str());
    return rc;
  }
  m_fd = rc;

  // Establish write lock on the file
  struct flock flk;
  flk.l_type   = F_WRLCK;
  flk.l_whence = SEEK_SET;
  flk.l_start  = 0;
  flk.l_len    = 0;

  do {
    rc = fcntl(m_fd, F_SETLKW, &flk);
  } while (rc<0 && errno==EINTR);
  if (rc<0) {
    // %m will be replaced by the string strerror(errno)
    logging::error("Error locking file %s: %m", fileName.c_str());
    ::close(m_fd);
    m_fd = -1;
    return rc;
  }

  // Register the file descriptor with cuFile
  CUfileDescr_t descr;
  memset(static_cast<void *>(&descr), 0, sizeof(descr));

  descr.handle.fd = m_fd;
  descr.type = CU_FILE_HANDLE_TYPE_OPAQUE_FD;
  if ( (rc = chkError(cuFileHandleRegister(&m_handle, &descr))) ) {
    logging::error("Failed to register file handle for fd %d", m_fd);
    ::close(m_fd);                      // Not close(): no handle to deregister
    m_fd = -1;
    return rc;
  }

  // The buffer itself is registered for the GdsFileWriter's lifetime, in the ctor

  _reset();

  return rc;
}

int GdsFileWriter::close()
{
  int rc = 0;
  if (m_fd >= 0) {
    _flush();

    // Undo the handle registration before closing the file it was made against
    cuFileHandleDeregister(m_handle);

    logging::debug("Closing fd %d", m_fd);
    rc = ::close(m_fd);
    if (rc == -1) {
      // %m will be replaced by the string strerror(errno)
      logging::error("Error closing fd %d: %m", m_fd);
    }
    m_fd = -1;
  }

  return rc;
}

void GdsFileWriter::_reset()
{
  m_count           = 0;
  m_fileOffset      = 0;
  m_batch_starttime = TimeStamp(0,0);
}

void GdsFileWriter::_flush()
{
  logging::debug("GdsFileWriter flushing %zu bytes to fd %d", m_count, m_fd);
  m_writing += 2;
  auto rc = _write();
  m_writing -= 2;
  // A short or failed flush loses the tail of the file, so say so rather than
  // discarding it silently along with m_count below
  if (rc != ssize_t(m_count))
    logging::error("Flush wrote %zd of %zu bytes; the file's tail is incomplete",
                   rc, m_count);
  m_count = 0;
  m_batch_starttime = TimeStamp(0,0);
}

ssize_t GdsFileWriter::_write()
{
  ssize_t rc = 0;
  if (m_count) {
    // writeParts() fills the buffer with async copies, so wait for them to land
    // before handing it to cuFile, which would otherwise write bytes that have
    // not arrived yet
    chkError(cudaStreamSynchronize(m_stream));

    rc = cuFileWrite(m_handle, m_buffer_d, m_count, m_fileOffset, 0);
    if (rc < 0) {
      if (IS_CUFILE_ERR(rc))
        logging::error("Write error: buffer %p, count %zu: %s (%zd)", m_buffer_d, m_count, CUFILE_ERRSTR(rc), rc);
      else
        // cufile.h: "Data path errors are captured via standard error codes", so rc
        // is -errno.  Name it from rc rather than from errno, which cuFile need not set
        logging::error("Write error: buffer %p, count %zu: %s (%zd)",
                       m_buffer_d, m_count, strerror(-rc), rc);
    } else {
      m_fileOffset += rc;
    }
  }

  return rc;
}

void GdsFileWriter::_copyParts(uint8_t* dst, const Part* parts, unsigned nParts)
{
  for (unsigned i = 0; i < nParts; ++i) {
    auto kind = parts[i].onGpu ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice;
    chkFatal(cudaMemcpyAsync(dst, parts[i].ptr, parts[i].size, kind, m_stream));
    dst += parts[i].size;
  }
}

void GdsFileWriter::writeParts(const Part* parts, unsigned nParts, size_t size, const TimeStamp timestamp)
{
  // triggered only when starting from scratch
  if (m_batch_starttime.value()==0) m_batch_starttime = timestamp;

  // rough calculation: ignore nanoseconds
  unsigned age_seconds = timestamp.seconds()-m_batch_starttime.seconds();
  // write out data if buffer full or batch is too old
  // can't be 1 second without a more precise age calculation, since
  // the seconds field could have "rolled over" since the last event
  if ((size > (m_bufferSize - m_count)) || age_seconds>2) {
    m_writing += 1;
    auto rc = _write();
    if (rc != ssize_t(m_count)) {
      // Nothing here can retire the buffer, so returning would re-present the same
      // bytes on the next event and spin.  _write() has logged the cause.
      logging::critical("File writing failed: rc %zd of %zu bytes", rc, m_count);
      exit(EXIT_FAILURE);
    }
    m_writing -= 1;
    // reset these to prepare for the new batch
    m_count = 0;
    m_batch_starttime = timestamp;
  }

  if (size > (m_bufferSize - m_count)) {
    logging::critical("Buffer size %zu is too small for dgram of size %zu",
                      m_bufferSize - m_count, size);
    exit(EXIT_FAILURE);
  }
  _copyParts(m_buffer_d + m_count, parts, nParts);
  m_count += size;
}

// ---

GdsFileWriterAsync::GdsFileWriterAsync(size_t bufferSize, bool dio) :
  GdsFileWriter (2 * bufferSize, dio),
  m_counts      {0, 0},
  m_bufOffset   {0, off_t(bufferSize)},
  m_index       (0),
  m_bytesWritten(0)
{
}

void GdsFileWriterAsync::_reset()
{
  m_counts[0]       = 0;
  m_counts[1]       = 0;
  m_index           = 0;
  m_bytesWritten    = 0;
  m_fileOffset      = 0;
  m_batch_starttime = TimeStamp(0,0);
}

void GdsFileWriterAsync::_flush()
{
  logging::debug("GdsFileWriterAsync flushing %zu bytes to fd %d", m_counts[m_index], m_fd);
  m_writing += 2;
  _write();
  m_writing -= 2;

  // Wait for the current write to complete and check its completion status
  chkError(cudaStreamSynchronize(m_stream));
  if (m_bytesWritten < 0) {
    if (m_bytesWritten == -1)
      logging::critical("cuFileWriteAsync IO error: %m");
    else
      logging::critical("cuFileWriteAsync error %zd: %s",
                        m_bytesWritten, CUFILE_ERRSTR(m_bytesWritten));
    exit(EXIT_FAILURE);
  }
  m_fileOffset += m_bytesWritten;

  m_counts[m_index] = 0;
  m_batch_starttime = TimeStamp(0,0);
}

void GdsFileWriterAsync::_write()
{
  // Wait for the previous write to complete and check its completion status
  chkError(cudaStreamSynchronize(m_stream));
  if (m_bytesWritten < 0) {
    if (m_bytesWritten == -1)
      logging::critical("cuFileWriteAsync IO error: %m");
    else
      logging::critical("cuFileWriteAsync error %zd: %s",
                        m_bytesWritten, CUFILE_ERRSTR(m_bytesWritten));
    exit(EXIT_FAILURE);
  }
  m_fileOffset += m_bytesWritten;

  if (m_counts[m_index]) {
    if (chkError(cuFileWriteAsync(m_handle, m_buffer_d, &m_counts[m_index],
                                   &m_fileOffset, &m_bufOffset[m_index],
                                   &m_bytesWritten, m_stream))) {
      logging::critical("Write error: buffer %p, count %zu", m_buffer_d, m_counts[m_index]);
      exit(EXIT_FAILURE);
    }
  }

  m_index = (m_index + 1) & 0x1;
}

void GdsFileWriterAsync::writeParts(const Part* parts, unsigned nParts, size_t size, const TimeStamp timestamp)
{
  // triggered only when starting from scratch
  if (m_batch_starttime.value()==0) m_batch_starttime = timestamp;

  // rough calculation: ignore nanoseconds
  unsigned age_seconds = timestamp.seconds()-m_batch_starttime.seconds();
  // write out data if buffer full or batch is too old
  // can't be 1 second without a more precise age calculation, since
  // the seconds field could have "rolled over" since the last event
  auto bufferSize = m_bufferSize / 2;   // For 2 ping pong buffers
  if ((size > (bufferSize - m_counts[m_index])) || age_seconds>2) {
    // Start a new write
    m_writing += 1;
    _write();
    m_writing -= 1;

    // reset these to prepare for the new batch
    m_counts[m_index] = 0;
    m_batch_starttime = timestamp;
  }

  if (size > (bufferSize - m_counts[m_index])) {
    logging::critical("Buffer size %zu is too small for dgram of size %zu",
                      bufferSize - m_counts[m_index], size);
    exit(EXIT_FAILURE);
  }
  _copyParts(m_buffer_d + m_bufOffset[m_index] + m_counts[m_index], parts, nParts);
  m_counts[m_index] += size;
}

// ---

HostFileWriter::HostFileWriter(size_t bufferSize, unsigned nBuffers, bool dio) :
  FileWriter       (),
  m_stream         (0),
  m_batch_starttime(0, 0),
  m_bufferSize     (bufferSize),
  m_free           (nBuffers),
  m_pend           (nBuffers),
  m_fd             (-1),
  m_dio            (dio),
  m_terminate      (false)
{
  for (unsigned i = 0; i < nBuffers; ++i) {
    uint8_t* buffer;
    if (chkError(hostAlloc(&buffer, m_bufferSize))) {
      logging::critical("Failed to allocate %zu B of pinned host memory for file writing",
                        m_bufferSize);
      abort();
    }
    m_buffers.push_back(buffer);
    m_free.push({buffer, 0});
  }
  logging::info("Allocated %.1f GB for %u buffers of %zu B in HostFileWriter",
                double(nBuffers * m_bufferSize)/1e9, nBuffers, m_bufferSize);

  m_thread = std::thread(&HostFileWriter::_writer, this);
}

HostFileWriter::~HostFileWriter()
{
  close();
  m_terminate = true;
  m_thread.join();
  for (auto buffer : m_buffers)  hostFree(buffer);
}

int HostFileWriter::registerStream(cudaStream_t stream)
{
  m_stream = stream;
  return 0;
}

int HostFileWriter::deregisterStream(cudaStream_t stream)
{
  if (!m_free.empty() && m_free.front().count)  _queue(); // The copies need the stream
  m_stream = 0;
  return 0;
}

int HostFileWriter::open(const std::string& fileName)
{
  if (m_fd >= 0) {
    logging::warning("open() closed an already open file");
    close();
  }

  auto oFlags = O_CREAT | O_WRONLY | O_TRUNC;
  if (m_dio)  oFlags |= O_DIRECT;
  logging::debug("Opening %s with direct I/O %s", fileName.c_str(), m_dio ? "on" : "off");
  int rc = ::open(fileName.c_str(), oFlags, S_IRUSR | S_IRGRP);
  if (rc == -1) {
    // %m will be replaced by the string strerror(errno)
    logging::error("Error creating file %s: %m", fileName.c_str());
    return rc;
  }
  m_fd = rc;

  // Establish write lock on the file
  struct flock flk;
  flk.l_type   = F_WRLCK;
  flk.l_whence = SEEK_SET;
  flk.l_start  = 0;
  flk.l_len    = 0;

  do {
    rc = fcntl(m_fd, F_SETLKW, &flk);
  } while (rc<0 && errno==EINTR);
  if (rc<0) {
    // %m will be replaced by the string strerror(errno)
    logging::error("Error locking file %s: %m", fileName.c_str());
    ::close(m_fd);
    m_fd = -1;
    return rc;
  }

  m_batch_starttime = TimeStamp(0,0);

  return 0;
}

int HostFileWriter::close()
{
  int rc = 0;
  if (m_fd >= 0) {
    _flush();

    logging::debug("Closing fd %d", m_fd);
    rc = ::close(m_fd);
    if (rc == -1) {
      // %m will be replaced by the string strerror(errno)
      logging::error("Error closing fd %d: %m", m_fd);
    }
    m_fd = -1;
  }

  return rc;
}

// Hand the buffer being filled to the writer thread once the copies into it have landed
void HostFileWriter::_queue()
{
  chkError(cudaStreamSynchronize(m_stream));
  Buffer buffer;
  m_free.pop(buffer);
  m_pend.push(buffer);
}

void HostFileWriter::_flush()
{
  if (!m_free.empty() && m_free.front().count)  _queue();
  m_pend.pendn();                       // Until the writer thread has written them all
  m_batch_starttime = TimeStamp(0,0);
}

void HostFileWriter::writeParts(const Part* parts, unsigned nParts, size_t size, const TimeStamp timestamp)
{
  // triggered only when starting from scratch
  if (m_batch_starttime.value()==0) m_batch_starttime = timestamp;

  // rough calculation: ignore nanoseconds
  unsigned age_seconds = timestamp.seconds()-m_batch_starttime.seconds();
  // write out data if buffer full or batch is too old
  // can't be 1 second without a more precise age calculation, since
  // the seconds field could have "rolled over" since the last event
  m_free.pend();                        // Blocks while the writer thread holds every buffer
  if ((size > (m_bufferSize - m_free.front().count)) || age_seconds>2) {
    if (m_free.front().count)  _queue();
    m_batch_starttime = timestamp;
    m_free.pend();
  }

  auto& buffer = m_free.front();
  if (size > (m_bufferSize - buffer.count)) {
    logging::critical("Buffer size %zu is too small for dgram of size %zu",
                      m_bufferSize - buffer.count, size);
    abort();
  }
  auto dst = buffer.data + buffer.count;
  for (unsigned i = 0; i < nParts; ++i) {
    if (parts[i].onGpu)
      chkFatal(cudaMemcpyAsync(dst, parts[i].ptr, parts[i].size, cudaMemcpyDeviceToHost, m_stream));
    else
      memcpy(dst, parts[i].ptr, parts[i].size);
    dst += parts[i].size;
  }
  buffer.count += size;
}

void HostFileWriter::_writer()
{
  logging::info("HostFileWriter is starting with process ID %ld", syscall(SYS_gettid));
  if (prctl(PR_SET_NAME, "drp/FileWriter", 0, 0, 0) == -1) {
    perror("prctl");
  }

  while (true) {
    m_pend.pend(std::chrono::milliseconds{100});
    if (m_pend.empty()) {
      if (m_terminate.load(std::memory_order_relaxed))  break;
      continue;
    }

    auto& buffer = m_pend.front();
    m_writing += 1;
    size_t written = 0;
    while (written < buffer.count) {
      auto rc = ::write(m_fd, buffer.data + written, buffer.count - written);
      if (rc < 0 && errno == EINTR)  continue; // Shutdown signals don't restart it
      if (rc < 0) {
        // Batches have arbitrary lengths; file systems enforcing O_DIRECT alignment refuse them
        if (errno == EINVAL && m_dio)
          logging::critical("Direct I/O write of %zu B refused (%m): use -k directIO=no on this file system",
                            buffer.count - written);
        else
          logging::critical("Writing %zu B to fd %d failed: %m", buffer.count - written, m_fd);
        abort();
      }
      written += rc;
    }
    m_writing -= 1;

    // Popped only now, so _flush()'s pendn() returns once the write is done
    Buffer done;
    m_pend.pop(done);
    done.count = 0;
    m_free.push(done);
  }

  logging::info("HostFileWriter is exiting");
}
