#include <stdio.h>
#include <string.h>
#include "toolparse.h"
#include "json.h"
int main(void) {
    const char *text = "<|tool_call_start|>[bash(command='ls', env={'HOME': '/root', 'X': 1}, retries=3, ok=True, nope=None)]<|tool_call_end|>";
    const char *pos = text;
    tool_call_t tc;
    int r = parse_one_tool_call(text, &pos, &tc);
    printf("rc=%d\nargs: %s\n", r, tc.args);
    return 0;
}
