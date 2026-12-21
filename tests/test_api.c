/* SPDX-License-Identifier: Unlicense */

/* Public API test: links libmatchcl.so and may only use matchcl_*
 * symbols -- the check that the hidden-visibility build exports nothing
 * else. Built by CMake, not installed. */

#include <matchcl.h>
#include <stdio.h>

int main(void)
{
    const char *v = matchcl_version();
    int abi = matchcl_abi_version();

    if (!v || !*v || abi != MATCHCL_ABI_VERSION) {
        fprintf(stderr, "test_api: bad version (ABI %d)\n", abi);
        return 1;
    }
    printf("matchcl %s (ABI %d)\n", v, abi);
    return 0;
}