#include <stdio.h>
#include <string.h>
#include "qma.h"
#include "toolparse.h"
#include "tools.h"
int main(void) {
    const char *s = "<|tool_call_start|>[bash(command='echo hello-from-lfm')]<|tool_call_end|>";
    const char *p = s;
    tool_call_t tc;
    int r = parse_one_tool_call(s, &p, &tc);
    printf("parse r=%d name=%s args=%s\n", r, tc.name, tc.args);
    if (r == 1) {
        char *result = NULL;
        int ok = tool_dispatch(tc.name, tc.args, &result);
        printf("dispatch ok=%d result: %s\n", ok, result ? result : "(null)");
    }
    return 0;
}
