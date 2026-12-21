# Turn a .cl kernel source into a C string header declaring
# `static const char <NAME>[]` (the name comes in with -DNAME=).
# SPDX-License-Identifier: Unlicense
file(READ "${IN}" content)
string(REPLACE "\\" "\\\\" content "${content}")
string(REPLACE "\"" "\\\"" content "${content}")
string(REPLACE "\n" "\\n\"\n\"" content "${content}")
file(WRITE "${OUT}"
  "/* Generated from ${IN}, do not edit. */\nstatic const char ${NAME}[] =\n\"${content}\";\n")