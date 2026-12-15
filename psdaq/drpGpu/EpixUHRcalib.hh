#pragma once

#include "CalibFetch.hh"

namespace Drp {
  namespace Gpu {

// The psana gain modes, (FHG FMG FLG1 FLG2 AHLG1 AHLG2 AMLG1 AMLG2), that gain bit
// values 0 and 1 select.  @todo: Placeholder until the 3x2's mapping is known.
static constexpr unsigned EpixUHRgainModes[]{0, 1};

// Fills cons, laid out [nModes][336*576], with the panel's constants for the run, from
// psdaq.configdb.epixuhr_calib's epixuhr_<what>, e.g. "pedestals" or "gain_factors".
// modes indexes psana's gain modes.  Appends notes for the operator, e.g. defaults used,
// to warns; failures are only logged.  The caller must hold the GIL.  Returns non-zero
// on failure.
inline int fetchEpixUHRconstants(const char* what, const std::string& serNo,
                                 const nlohmann::json& runInfo,
                                 const unsigned* modes, unsigned nModes,
                                 std::vector<float>& cons,
                                 std::vector<std::string>& warns)
{
  using logging = psalg::SysLog;

  std::string exp;
  unsigned    run;
  runOf(runInfo, exp, run);

  auto pyModes = PyList_New(nModes);
  for (unsigned i = 0; i < nModes; ++i)
    PyList_SET_ITEM(pyModes, i, PyLong_FromUnsignedLong(modes[i]));
  auto const func = std::string("epixuhr_") + what;
  auto args = Py_BuildValue("(ssIN)", serNo.c_str(), exp.c_str(), run, pyModes);
  if (fetchCalibConstants("Gpu::EpixUHR", "psdaq.configdb.epixuhr_calib", func.c_str(),
                          args, cons, warns)) {
    logging::error("Gpu::EpixUHR: no %s loaded for %s", what, serNo.c_str());
    return 1;
  }
  logging::info("Gpu::EpixUHR: loaded %s of %s for %s run %u",
                what, serNo.c_str(), exp.c_str(), run);
  return 0;
}

  } // Gpu
} // Drp
