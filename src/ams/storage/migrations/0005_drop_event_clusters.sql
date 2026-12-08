-- 0005_drop_event_clusters.sql — remove a table nothing reads.
--
-- ``event_clusters`` was created with the rest of L4 because §4 lists 事件簇 as one of the
-- four view objects. Nothing ever wrote to it and nothing ever read from it: the induction
-- that was actually built clusters facts by semantic slot (``ams.reflect.cluster_events``)
-- and stores the result as a ``views`` row, which is a different object with a different
-- identity.
--
-- Keeping it costs more than the space. A table with a design name and no producer makes a
-- reader believe event clustering exists, and the next person to work on L4 will start by
-- trying to populate it. This project's own rule is that dead, speculative infrastructure
-- is a liability, so the table goes rather than being left as an intention.
--
-- If event clustering is built later it gets its own migration, with its own consumers.

DROP TABLE IF EXISTS event_clusters;
