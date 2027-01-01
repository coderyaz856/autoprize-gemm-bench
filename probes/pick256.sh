#!/bin/bash
# 256 and 512 with the new public entries.
mv probes/pick probes/pick_all; mkdir -p probes/pick; cp -r probes/pick_all/256 probes/pick_all/512 probes/pick/; LEADS="39087 39033 34749 38717 37975 38403 34323 38048" SECS=${SECS:-300} bash probes/pick.sh
