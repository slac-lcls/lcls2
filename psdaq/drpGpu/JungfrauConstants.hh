#pragma once

#include "CalibFetch.hh"

namespace Drp {
  namespace Gpu {

// Fills cons, laid out [NRanges][nModules][512*1024] as JungfrauCalib indexes it, with
// the modules' constants for the run, from psdaq.configdb.jungfrau_calib's
// jungfrau_<what>, "pedestals" or "gain_factors".  calibDet, if not empty, names the
// calibdb detector to take them from.  Appends notes for the operator to warns.  The
// caller must hold the GIL.  Returns non-zero on failure.
inline int fetchJungfrauConstants(const char* what,
                                  const std::vector<std::string>& serNos,
                                  const std::vector<unsigned>& segNos,
                                  const std::string& calibDet,
                                  const nlohmann::json& runInfo,
                                  std::vector<float>& cons,
                                  std::vector<std::string>& warns)
{
  using logging = psalg::SysLog;

  std::string exp;
  unsigned    run;
  runOf(runInfo, exp, run);

  auto pySerNos = PyList_New(serNos.size());
  auto pySegNos = PyList_New(segNos.size());
  for (size_t i = 0; i < serNos.size(); ++i)
    PyList_SET_ITEM(pySerNos, i, PyUnicode_FromString(serNos[i].c_str()));
  for (size_t i = 0; i < segNos.size(); ++i)
    PyList_SET_ITEM(pySegNos, i, PyLong_FromUnsignedLong(segNos[i]));
  auto const func = std::string("jungfrau_") + what;
  auto args = Py_BuildValue("(NNsIs)", pySerNos, pySegNos, exp.c_str(), run, calibDet.c_str());
  if (fetchCalibConstants("Gpu::Jungfrau", "psdaq.configdb.jungfrau_calib", func.c_str(),
                          args, cons, warns)) {
    logging::error("Gpu::Jungfrau: no %s loaded", what);
    return 1;
  }
  logging::info("Gpu::Jungfrau: loaded %s of %zu module(s) for %s run %u",
                what, serNos.size(), exp.c_str(), run);
  return 0;
}

  } // Gpu
} // Drp
