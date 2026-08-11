#include <stdio.h>
#include <string.h>
#include "qma.h"
#include "toolparse.h"
int main(void) {
    const char *cases[] = {
        "<|tool_call_start|>[read_file(path='src/main.c')]<|tool_call_end|>",
        "<|tool_call_start|>[bash(command=\"ls -la\"), read_file(path='x.c')]<|tool_call_end|>",
        "<|tool_call_start|>[get_weather(location=\"Paris\", units='metric', temp=21.5, windy=True, tags=['a','b'])]<|tool_call_end|>",
        "<|tool_call_start|>[edit(path='f', old=\"line1\\nline2\", new='x')]<|tool_call_end|>",
        "<|tool_call_start|>[ls()]<|tool_call_end|>[ls()]<|tool_call_end|> trailing",
        "<|tool_call_start|>[bash(command='echo hi')]<|tool_call_end|>done",
        "no tool call here",
        NULL
    };
    for (int c = 0; cases[c]; c++) {
        printf("CASE: %s\n", cases[c]);
        const char *p = cases[c];
        int n = 0;
        for (;;) {
            tool_call_t tc;
            int r = parse_one_tool_call(cases[c], &p, &tc);
            if (r == 1) {
                printf("  call %d: name='%s' args=%s\n", n++, tc.name, tc.args);
                continue;
            }
            if (r == -1) { printf("  MALFORMED (skipped)\n"); continue; }
            break;  /* 0 */
        }
        printf("  total calls: %d\n\n", n);
    }
    return 0;
}
