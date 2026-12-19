#pragma once

#include <cstddef>                      // size_t
#include <cstdint>                      // uint*_t
#include <string>
#include <vector>
#include <atomic>
#include <thread>

#include <cuda_runtime.h>
#include "cufile.h"                     // CUfileHandle_t

#include "drp/FileWriterBase.hh"
#include "psdaq/service/Fifo.hh"

namespace Drp {
  namespace Gpu {

// The recorder's writers: datagram parts in GPU memory are copied on the recorder's stream
class FileWriter : public Drp::FileWriterBase
{
public:
  struct Part                           // A piece of a datagram, in host or GPU memory
  {
    const void* ptr;
    size_t      size;
    bool        onGpu;
  };
public:
  virtual int registerStream(cudaStream_t) = 0;
  virtual int deregisterStream(cudaStream_t) = 0;
  // Writes the datagram of size bytes that parts make up, in order
  virtual void writeParts(const Part* parts, unsigned nParts, size_t size, const XtcData::TimeStamp) = 0;
  virtual size_t bufferSize() const = 0; // The largest datagram it can write
  void writeEvent(const void* devPtr, size_t size, const XtcData::TimeStamp ts) override
  {
    Part part{devPtr, size, true};
    writeParts(&part, 1, size, ts);
  }
};

// Writes from GPU memory with cuFile (GPUDirect Storage)
class GdsFileWriter : public FileWriter
{
public:
  GdsFileWriter(size_t bufferSize, bool dio);
  ~GdsFileWriter() override;
  size_t bufferSize() const override { return m_bufferSize; } // cuFile may have clamped it
  static void dumpProperties();
  int registerStream(cudaStream_t) override;
  int deregisterStream(cudaStream_t) override;
  int open(const std::string& fileName) override;
  int close() override;
  void writeParts(const Part* parts, unsigned nParts, size_t size, const XtcData::TimeStamp) override;
protected:
  void _copyParts(uint8_t* dst, const Part* parts, unsigned nParts);
private:
  virtual void _reset();
  virtual void _flush();
  ssize_t _write();
protected:
  cudaStream_t       m_stream;
  CUfileHandle_t     m_handle;
  XtcData::TimeStamp m_batch_starttime;
  uint8_t*           m_buffer_d;        // device pointer
  off_t              m_fileOffset;
  size_t             m_bufferSize;
  int                m_fd;
  bool               m_dio;
private:
  size_t             m_count;
};

class GdsFileWriterAsync : public GdsFileWriter
{
public:
  GdsFileWriterAsync(size_t bufferSize, bool dio);
  size_t bufferSize() const override { return m_bufferSize / 2; } // Two ping-pong halves
  void writeParts(const Part* parts, unsigned nParts, size_t size, const XtcData::TimeStamp) override;
protected:
  void _reset() override;
  void _flush() override;
private:
  void _write();
private:
  size_t   m_counts[2];
  off_t    m_bufOffset[2];
  size_t   m_index;
  ssize_t  m_bytesWritten;
};

// Copies datagrams into pinned host buffers, which a thread of its own writes to the file
class HostFileWriter : public FileWriter
{
public:
  HostFileWriter(size_t bufferSize, unsigned nBuffers, bool dio);
  ~HostFileWriter() override;
  size_t bufferSize() const override { return m_bufferSize; }
  int registerStream(cudaStream_t) override;
  int deregisterStream(cudaStream_t) override;
  int open(const std::string& fileName) override;
  int close() override;
  void writeParts(const Part* parts, unsigned nParts, size_t size, const XtcData::TimeStamp) override;
private:
  struct Buffer
  {
    uint8_t* data;
    size_t   count;
  };
  void _queue();
  void _flush();
  void _writer();
private:
  cudaStream_t       m_stream;
  XtcData::TimeStamp m_batch_starttime;
  size_t             m_bufferSize;
  std::vector<uint8_t*> m_buffers;
  Pds::FifoW<Buffer> m_free;            // The front one is being filled
  Pds::FifoW<Buffer> m_pend;            // Filled, awaiting the writer thread
  int                m_fd;
  bool               m_dio;
  std::atomic<bool>  m_terminate;
  std::thread        m_thread;
};

  } // Gpu
} // Drp
