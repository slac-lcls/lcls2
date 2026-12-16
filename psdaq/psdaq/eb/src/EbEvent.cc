#include "EbEvent.hh"
#include "EventBuilder.hh"

#include "xtcdata/xtc/Dgram.hh"

#include <new>
#include <stdlib.h>

using namespace XtcData;
using namespace Pds;
using namespace Pds::Eb;

// Revisit: Fix stale comments:
/*
** ++
**
**   Constructor. The creation of an event is initiated by the event builder,
**   whose identity is passed and saved by the event ("eb"). The builder
**   also provides the set of participants for this event ("contract"),
**   the packet which initiated the construction of the event ("packet"),
**   and the location in the pending queue ("after") at which the event
**   should insert itself. the packet will be used to determine the
**   sequence number of the event. Note, that the event keeps a (single)
**   linked list of each packet contribution. This list doubles as the
**   DMA list passed to the Universe's DMA engine.
**
** --
*/

EbEvent::EbEvent(uint64_t            contract,
                 uint64_t            inputs,
                 unsigned            sources,
                 EbEvent*            after,
                 const EbDgram*      cdg,
                 unsigned            immData,
                 const time_point_t& t0) :
  _pid     (cdg->pulseId()),
  _contract(contract),
  _inputs  (inputs),
  _t0      (t0),
  _immData (immData),                   // May be 0 (invalid), else valid
  _damage  (0),
  _creator (cdg),
  _last    (_contributions),
  _first   (_contributions + sources),
  _end     (_contributions + sources)
{
  _place(cdg);

  _size      = cdg->xtc.sizeofPayload();

  _remaining = contract & ~(1ull << cdg->xtc.src.value());
  if (_remaining == contract)           // Make sure some bit was taken down
  {
    fprintf(stderr, "%s:\n  Source %u isn't in contract %016lx "
            "for %s @ %p, PID %014lx, RoGs %04hx\n",
            __PRETTY_FUNCTION__, cdg->xtc.src.value(), contract,
            TransitionId::name(cdg->service()), cdg, cdg->pulseId(),
            cdg->readoutGroups());
    throw "Fatal: _remaining == contract";
  }

  connect(after);
}

/*
** ++
**
**    This function is used to ADD a new contribution to the event. The
**    contribution is identified by the input argument. The function will
**    refresh its living counter (see "isAlive"), add the contribution
**    onto the DMA list, initializing the part of the packet which will
**    be used by the DMA engine (principally, its size and VME address),
**    and finally, mark off the contribution from its "remaining" list.
**    A pointer to the object itself is returned.
**
** --
*/

EbEvent* EbEvent::_add(const EbDgram* cdg, unsigned immData)
{
  if (immData > MAX_ENTRIES)            // Require some upper bits to be set
    _immData = immData;                 // Don't overwrite a valid value with 0

  _place(cdg);

  _size     += cdg->xtc.sizeofPayload();

  uint64_t remaining = _remaining;
  _remaining = remaining & ~(1ull << cdg->xtc.src.value());
  if (_remaining == remaining)          // Make sure some bit was taken down
  {
    fprintf(stderr, "%s:\n  Source %u didn't affect remaining %016lx "
            "for %s @ %p, PID %014lx, RoGs %04hx, contract %016lx, creator PID %014lx\n",
            __PRETTY_FUNCTION__, cdg->xtc.src.value(), remaining,
            TransitionId::name(cdg->service()), cdg, cdg->pulseId(),
            cdg->readoutGroups(), _contract, creator()->pulseId());
    throw "Fatal: _remaining == remaining";
  }

  return this;
}

/*
** ++
**
**    Simple debugging tool to format and dump the contents of the object...
**
** --
*/

#include <stdio.h>
#include <chrono>

void EbEvent::dump(unsigned detail, int number)
{
  using ms_t = std::chrono::milliseconds;

  const EbDgram* contrib = creator();

  auto svc = contrib->service();
  auto ctl = contrib->control();
  auto env = contrib->env;
  auto src = contrib->xtc.src.value();
  auto now = fast_monotonic_clock::now();
  auto age   {now - _t0};

  if (!detail)
    fprintf(stderr, "  %12s seq %014lx ctl %02x env %08x sz %6zd src %2u rem %016lx con %016lx age %ld ms latency %ld ms\n",
            TransitionId::name(svc), sequence(), ctl, env, _size, src, _remaining, _contract,
            std::chrono::duration_cast<ms_t>(age).count(),
            latency<ms_t>(contrib->time));
  else
    fprintf(stderr, "  Event #%2d @ %16p nxt %16p prv %16p seq %014lx ctl %02x env %08x sz %6zd src %2u rem %016lx con %016lx age %ld ms latency %ld ms\n",
            number, this, forward(), reverse(), sequence(), ctl, env, _size, src, _remaining, _contract,
            std::chrono::duration_cast<ms_t>(age).count(),
            latency<ms_t>(contrib->time));

  //printf("   Event #%d @ address %p has sequence %014lX\n",
  //       number, this, sequence());
  //printf("    Forward link -> %p, Backward link -> %p\n",
  //       forward(), reverse());
  //printf("    Contributors remaining/requested = %016lX/%016lX\n",
  //       _remaining, _contract);
  //printf("    Total size (in bytes) = %zd\n", _size);
  //
  //printf("    Creator (%p) was @ source %02x with an environment of 0x%08x\n",
  //       contrib,
  //       contrib->xtc.src.value(),
  //       contrib->env);
  //
  //const EbDgram** const  last    = end();
  //printf("    Contributors to this event:\n");
  //while(++current != last)
  //{
  //  contrib = *current;
  //  printf("     %p: src %02x seq %014lx size %08x env 0x%08x\n",
  //         contrib,
  //         contrib->xtc.src.value(),
  //         contrib->pulseId(),
  //         contrib->xtc.sizeofPayload(),
  //         contrib->env);
  //}
}
