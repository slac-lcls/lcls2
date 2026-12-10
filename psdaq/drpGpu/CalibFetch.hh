#pragma once

#include <Python.h>
#include <nlohmann/json.hpp>

#include <cstring>
#include <string>
#include <vector>

#include "psalg/utils/SysLog.hh"

namespace Drp {
  namespace Gpu {

// The experiment and run number from BeginRun's run info, or "" and 0
inline void runOf(const nlohmann::json& runInfo, std::string& exp, unsigned& run)
{
  exp.clear();
  run = 0;
  if (runInfo.contains("run_info")) {
    auto const& info = runInfo["run_info"];
    // A wrong type would throw out of BeginRun; leave the default instead
    if (info.contains("experiment_name") && info["experiment_name"].is_string())
      exp = info["experiment_name"];
    if (info.contains("run_number") && info["run_number"].is_number_unsigned())
      run = info["run_number"];
  }
}

// Fills cons from <module>.<func>(*args), which returns (float32 bytes or None, [warnings]).
// Steals args.  Appends the warnings, notes for the operator, to warns; failures are
// only logged.  The caller must hold the GIL.  Returns non-zero on failure.
inline int fetchCalibConstants(const char* who, const char* module, const char* func,
                               PyObject* args, std::vector<float>& cons,
                               std::vector<std::string>& warns)
{
  using logging = psalg::SysLog;

  auto pyModule = PyImport_ImportModule(module);
  if (!pyModule) {
    PyErr_Print();
    logging::error("%s: %s failed to import", who, module);
    Py_XDECREF(args);
    return 1;
  }
  auto pyFunc = PyObject_GetAttrString(pyModule, func);
  Py_DECREF(pyModule);
  auto result = pyFunc && args ? PyObject_CallObject(pyFunc, args) : nullptr;
  Py_XDECREF(pyFunc);
  Py_XDECREF(args);
  if (!result || !PyTuple_Check(result) || PyTuple_Size(result) != 2) {
    if (PyErr_Occurred())  PyErr_Print();
    logging::error("%s: %s.%s raised or returned an unexpected type", who, module, func);
    Py_XDECREF(result);
    return 1;
  }
  auto msgs = PyTuple_GetItem(result, 1);         // Borrowed
  if (PyList_Check(msgs)) {
    for (Py_ssize_t i = 0; i < PyList_Size(msgs); ++i) {
      auto msg = PyUnicode_AsUTF8(PyList_GetItem(msgs, i));
      if (msg)  warns.push_back(msg);
      else      PyErr_Clear();          // Else the next C-API call fails on it
    }
  }
  int err{1};
  auto bytes = PyTuple_GetItem(result, 0);        // Borrowed
  if (PyBytes_Check(bytes) && size_t(PyBytes_Size(bytes)) == cons.size() * sizeof(cons[0])) {
    memcpy(cons.data(), PyBytes_AsString(bytes), cons.size() * sizeof(cons[0]));
    err = 0;
  } else if (bytes != Py_None) {
    logging::error("%s: %s returned %zd bytes, not %zu", who, func,
                   PyBytes_Check(bytes) ? PyBytes_Size(bytes) : -1, cons.size() * sizeof(cons[0]));
  }
  Py_DECREF(result);
  return err;
}

  } // Gpu
} // Drp
