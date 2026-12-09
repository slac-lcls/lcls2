# Integration diff against PR331 base

New test files are directly available in the checkout.

```diff
diff --git a/.github/workflows/run_psana_tests.yaml b/.github/workflows/run_psana_tests.yaml
index 246bd4526..86358ccc0 100644
--- a/.github/workflows/run_psana_tests.yaml
+++ b/.github/workflows/run_psana_tests.yaml
@@ -60,6 +60,8 @@ jobs:
           # regardless of credentials, so the test asserts on uncalibrated
           # fallback data. Root cause not yet resolved; see repo history.
           pytest psana/psana/tests/test_HBins.py \
+                 psana/psana/tests/test_smd0_cleanup.py \
+                 psana/psana/tests/test_eb_cleanup.py \
                  psana/psana/tests/test_callback_batch_interface.py \
                  psana/psana/tests/test_callback_chunk_state.py \
                  psana/psana/tests/test_callback_iterator.py \
diff --git a/CHANGELOG.md b/CHANGELOG.md
index 94a274803..ff614bf0e 100644
--- a/CHANGELOG.md
+++ b/CHANGELOG.md
@@ -30,6 +30,7 @@ See [docs/CHANGELOG_GUIDE.md](docs/CHANGELOG_GUIDE.md) for how to add entries.

 ### Fixed

+- Fixed MPI cleanup to check every distinct EventBuilder and BigData rank for final transitions and consume follow-up requests before termination, preserving GPU packet envelopes. @monarin [#331](https://github.com/slac-lcls/lcls2/pull/331)
 - Fixed stale MPI termination messages and final EventBuilder requests leaking into the next run of a multi-run DataSource. @amandashack [#326](https://github.com/slac-lcls/lcls2/pull/326)
 - Fixed repeated-run MPI callback hangs after the master/GPU integration by exhausting step transport at EndRun while preserving detached CPU Step lifetime. Includes the PR326 termination fixes and regression coverage. @monarin [#331](https://github.com/slac-lcls/lcls2/pull/331)
 - Reduced psana GPU input submission overhead by validating group plans together,
diff --git a/psana/psana/psexp/node.py b/psana/psana/psexp/node.py
index 5a543675d..339fae14b 100644
--- a/psana/psana/psexp/node.py
+++ b/psana/psana/psexp/node.py
@@ -699,14 +699,21 @@ class Smd0(object):

         # check if there are missing steps to be sent
         requests = [MPI.REQUEST_NULL for i in range(self.comms.smd_size - 1)]
-        remaining = self.comms.n_smd_nodes
+        unchecked_ebs = set(range(1, self.comms.smd_size))
         owed_requests = set()
-        while remaining > 0:
+        while unchecked_ebs:
             _drain_requests()
             if eb_request_queue:
                 rankreq[0] = eb_request_queue.pop(0)
             else:
                 self._request_rank(rankreq)
+            eb_rank = int(rankreq[0])
+            if eb_rank not in unchecked_ebs:
+                # A checked EB is requesting again after its step-only packet.
+                # Consume that final request without skipping an unchecked EB.
+                owed_requests.remove(eb_rank)
+                continue
+            unchecked_ebs.remove(eb_rank)
             missing_step_views = self.step_hist.get_buffer(rankreq[0], smd0=True)
             repack_smds[rankreq[0]] = self.smdr_man.smdr.repack_parallel(
                 missing_step_views,
@@ -721,7 +728,6 @@ class Smd0(object):
                 # An EB that gets a step-only message answers it with one
                 # more data request before it sees the kill below.
                 owed_requests.add(int(rankreq[0]))
-            remaining -= 1
         wait_for(requests)

         # Consume those final requests, so none is left queued in smd_comm
@@ -1225,79 +1231,57 @@ class EventBuilderNode(object):

         batches = {}

-        # Check if any of the waiting bds need missing steps from the last batch
+        # Check each BD once, including requests already received while batching.
         self._init_requests()
-        copied_waiting_bds = waiting_bds[:]
-        for dest_rank in copied_waiting_bds:
-            missing_step_views = self.step_hist.get_buffer(dest_rank)
-            # Wrap like every data send: BD _unpack_batch expects the
-            # pack(smd, gpubat1) two-packet format on non-empty messages.
-            # An unwrapped step batch with exactly two packets is misparsed
-            # as GPUBAT1 on GPU BD ranks (bad gpu batch magic).
-            _repacked = repack_for_bd(
-                bytearray(), missing_step_views, self.configs, client=dest_rank
+        unchecked_bds = set(range(1, n_bd_nodes + 1))
+        owed_requests = set()
+        while unchecked_bds:
+            if waiting_bds:
+                rankreq[0] = waiting_bds.pop(0)
+            else:
+                self._request_rank(rankreq)
+            bd_rank = int(rankreq[0])
+            if bd_rank not in unchecked_bds:
+                # Consume the final request without skipping an unchecked BD.
+                owed_requests.remove(bd_rank)
+                continue
+            unchecked_bds.remove(bd_rank)
+            missing_step_views = self.step_hist.get_buffer(bd_rank)
+            repacked = repack_for_bd(
+                bytearray(), missing_step_views, self.configs, client=bd_rank
             )
-            batches[dest_rank] = (
-                self.pack(_repacked, bytearray()) if _repacked else _repacked
+            # Preserve the SMD/GPU two-packet envelope for nonempty replies.
+            batches[bd_rank] = (
+                self.pack(repacked, bytearray()) if repacked else repacked
             )
-            if batches[dest_rank]:
+            if batches[bd_rank]:
                 self.logger.debug(
-                    f"TIMELINE 12.2 EB{self.comms.world_rank}SENDMISSINGSTEPTOBD{dest_rank+1} {time.monotonic()}",
+                    f"TIMELINE 12.5 EB{self.comms.world_rank}SENDMISSINGSTEPTOBD{bd_rank+1} {time.monotonic()}",
                 )
-                self.requests[dest_rank - 1] = bd_comm.Isend(
-                    batches[dest_rank], dest_rank
+                self.requests[bd_rank - 1] = bd_comm.Isend(
+                    batches[bd_rank], dest=bd_rank
                 )
                 self.logger.debug(
-                    f"TIMELINE 12.3 EB{self.comms.world_rank}SENDMISSINGSTEPTOBD{dest_rank+1} {time.monotonic()}",
+                    f"TIMELINE 12.6 EB{self.comms.world_rank}SENDMISSINGSTEPTOBD{bd_rank+1} {time.monotonic()}",
                 )
-                waiting_bds.remove(dest_rank)
+                # A step-only response causes one more request before termination.
+                owed_requests.add(bd_rank)
         wait_for(self.requests)

-        self.logger.debug(
-            f"TIMELINE 12.4 EB{self.comms.world_rank}DONEMISSSTEPS {time.monotonic()}",
-        )
-
-        # Check if the rest of bds need missing steps from the last batch
-        self._init_requests()
-        for i in range(n_bd_nodes - len(waiting_bds)):
+        # Consume final requests before sending termination to every BD.
+        while owed_requests:
             self._request_rank(rankreq)
-            missing_step_views = self.step_hist.get_buffer(rankreq[0])
-            _repacked = repack_for_bd(
-                bytearray(), missing_step_views, self.configs, client=rankreq[0]
-            )
-            batches[rankreq[0]] = (
-                self.pack(_repacked, bytearray()) if _repacked else _repacked
-            )
-            if batches[rankreq[0]]:
-                self.logger.debug(
-                    f"TIMELINE 12.5 EB{self.comms.world_rank}SENDMISSINGSTEPTOBD{rankreq[0]+1} {time.monotonic()}",
-                )
-                self.requests[rankreq[0] - 1] = bd_comm.Isend(
-                    batches[rankreq[0]], dest=rankreq[0]
-                )
-                self.logger.debug(
-                    f"TIMELINE 12.6 EB{self.comms.world_rank}SENDMISSINGSTEPTOBD{rankreq[0]+1} {time.monotonic()}",
-                )
-            else:
-                waiting_bds.append(rankreq[0])
-        wait_for(self.requests)
+            owed_requests.remove(int(rankreq[0]))

         self.logger.debug(
             f"TIMELINE 12.7 EB{self.comms.world_rank}DONE {time.monotonic()}",
         )

-        # end While True: done - kill idling nodes
+        # Every BD now has a received request waiting for termination.
         self._init_requests()
-        for dest_rank in waiting_bds:
+        for dest_rank in range(1, n_bd_nodes + 1):
             self.requests[dest_rank - 1] = bd_comm.Isend(bytearray(), dest=dest_rank)
         wait_for(self.requests)
-
-        # - kill all other nodes
-        self._init_requests()
-        for i in range(n_bd_nodes - len(waiting_bds)):
-            self._request_rank(rankreq)
-            self.requests[rankreq[0] - 1] = bd_comm.Isend(bytearray(), dest=rankreq[0])
-        wait_for(self.requests)
         if not bypass_bd:
             bd_stats = self._format_bd_read_stats(self._bd_pending_chunk_id)
             if bd_stats:
```
