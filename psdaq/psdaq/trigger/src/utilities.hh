#ifndef Pds_Trg_utilities_hh
#define Pds_Trg_utilities_hh

#include "psdaq/service/Dl.hh"
#include <nlohmann/json.hpp>
#include "psalg/utils/SysLog.hh"

#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>

#include "rapidjson/document.h"


namespace Pds {
  namespace Trg {

    int fetchDocument(const std::string&   connectMsg,
                      const std::string&   configAlias,
                      const std::string&   section,
                      rapidjson::Document& top);

    // The TEB and the DRPs must agree on this: buildAll, or the alias minus its _<N>
    // segment suffix is one of buildDets' comma-separated names
    inline bool contributes(const nlohmann::json& top, const std::string& alias)
    {
      using logging = psalg::SysLog;

      auto found = alias.rfind('_');
      if ((found == std::string::npos) || (found + 1 == alias.size()) ||
          (alias.find_first_not_of("0123456789", found + 1) != std::string::npos))
      {
        logging::critical("Alias '%s' doesn't end in _<N>", alias.c_str());
        abort();
      }

      if (top.contains("buildAll") && (top["buildAll"] == 1))  return true;
      if (!top.contains("buildDets"))  return false;

      const auto detName{alias.substr(0, found)};
      std::istringstream dets{top["buildDets"].get<std::string>()};
      std::string name;
      while (std::getline(dets, name, ','))
      {
        name.erase(0, name.find_first_not_of(' '));
        name.erase(name.find_last_not_of(' ') + 1);
        if (name == detName)  return true;
      }
      return false;
    }

    template <typename T>
    class Factory
    {
    public:
      Factory() : _object(nullptr) {}
      ~Factory() { if (_object)  delete _object; }
    public:
      T* create(const std::string& soname,
                const std::string& symbol);
    private:
      typedef T* Create_t();
      Pds::Dl _dl;
      T*      _object;
    };
  };
};


template <typename T>
T* Pds::Trg::Factory<T>::create(const std::string& soname,
                                const std::string& symbol)
{
  using namespace rapidjson;
  using logging = psalg::SysLog;

  logging::debug("Loading library '%s'", soname.c_str());

  if (_object)                          // If the object exists,
  {
    delete _object;                     // delete it before unloading the lib
    _object = nullptr;
  }

  // Lib must remain open during Unconfig transition
  _dl.close();                          // If a lib is open, close it first

  if (_dl.open(soname, RTLD_LAZY))
  {
    logging::debug("Error opening library '%s' for symbol '%s'",
                   soname.c_str(), symbol.c_str());
    return nullptr;
  }

  Create_t* createFn = reinterpret_cast<Create_t*>(_dl.loadSymbol(symbol.c_str()));
  if (!createFn)
  {
    logging::debug("Symbol '%s' not found in %s", symbol.c_str(), soname.c_str());
    return nullptr;
  }
  _object = createFn();
  if (!_object)
  {
    logging::debug("Error calling %s", symbol.c_str());
    return nullptr;
  }
  logging::debug("Loaded library '%s'", soname.c_str());
  return _object;
}

#endif
