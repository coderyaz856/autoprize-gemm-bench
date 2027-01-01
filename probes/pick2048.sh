#!/bin/bash
mv probes/pick probes/pick_all; mkdir -p probes/pick; cp -r probes/pick_all/2048 probes/pick/; LEADS="33939 35547 37940 34583" SECS=${SECS:-500} bash probes/pick.sh
