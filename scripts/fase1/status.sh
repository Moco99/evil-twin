#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
echo "Descarga: $(du -sh $Q/hf | cut -f1) / ~114G"; tail -1 $Q/logs/paso3-download.log | cut -c1-120
echo "Build: $(tail -1 $Q/logs/paso2-build.log | cut -c1-100)"
ls -lh $Q/gguf 2>/dev/null; df -h ~ | tail -1
