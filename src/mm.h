/* SPDX-License-Identifier: Unlicense */

/* MetaMonitor slots (https://github.com/YannChemin/MetaMonitor): small
 * JSON files replaced atomically in a spool directory, so a monitor can
 * show what the library is doing. Best effort: no spool, no slots, and
 * a missing or unwritable spool never fails the run. */

#ifndef MATCHCL_MM_H
#define MATCHCL_MM_H

#include <limits.h>

struct mm_slot {
    char dir[PATH_MAX]; /* spool directory, empty when none is usable */
    char id[80];        /* slot file name (no extension) */
    double last;        /* time of the last write, for the throttle */
};

/* Look the spool directory up (METAMONITOR_SPOOL, else
 * $XDG_RUNTIME_DIR/metamonitor/slots or /run/user/<uid>/...) and name
 * the slot id. */
void mm_init(struct mm_slot *s, const char *id);

/* Write the slot: percent 0..100, detail free text, state "running",
 * "done" or "failed". At most one write per second unless force. */
void mm_write(struct mm_slot *s, const char *name, double percent,
              const char *detail, const char *state, int force);

#endif /* MATCHCL_MM_H */