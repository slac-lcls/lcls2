#pragma once

#include "xtcdata/xtc/VarDef.hh"

namespace Drp {

// One module's event data, as psana's jungfrau_raw_0_2_0 reads it.  The GPU DRP writes
// the same fields from a kernel, so the packed layout (DescData: no padding) is fixed.
class JungfrauDef : public XtcData::VarDef
{
public:
    enum index
    {
        raw,
        frame_cnt,
        timestamp,
        hotPixelThresh,
        numHotPixels,
        maxHotPixels,
    };

    JungfrauDef()
    {
        NameVec.push_back({"raw", XtcData::Name::UINT16, 3});
        NameVec.push_back({"frame_cnt", XtcData::Name::UINT64});
        NameVec.push_back({"timestamp", XtcData::Name::UINT64});
        NameVec.push_back({"hotPixelThresh", XtcData::Name::UINT16}); // ADU Threshold for hot pixel
        NameVec.push_back({"numHotPixels", XtcData::Name::UINT32}); // Number pixels above threshold
        NameVec.push_back({"maxHotPixels", XtcData::Name::UINT32}); // Maximum number of hot pixels before tripping
    }
};

} // namespace Drp
