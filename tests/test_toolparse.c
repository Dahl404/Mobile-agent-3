#include <stdio.h>
#include <string.h>
#include "toolparse.h"
#include "json.h"
#include <stdio.h>
#include <string.h>
#include "toolparse.h"
#include "json.h"
static int one(const char *name, const char *body) {
    char text[4096];
    snprintf(text, sizeof(text), "<|tool_call_start|>[%s]<|tool_call_end|>", body);
    const char *pos = text;
    tool_call_t tc;
    int r = parse_one_tool_call(text, &pos, &tc);
    int ok = (r == 1) && json_parse(tc.args) != NULL;
    printf("%-28s parse=%d json=%s%s\n", name, r, ok ? "OK" : "FAIL", ok ? "" : "  <-- BAD");
    return ok ? 0 : 1;
}
int main(void) {
    fprintf(stderr, "toolparse regression\n");
    int bad = 0;
    bad += one("apostrophe", "write(path='pancakes_recipe.txt', content='Don\\'t overmix the batter')");
    bad += one("doublequote", "write(path='a.txt', content='say \\\"hi\\\" now')");
    bad += one("unicode", "write(path='a.txt', content='caf\\u00e9 au lait')");
    bad += one("dict-args", "bash(command='ls', env={'HOME': '/root', 'X': 1}, retries=3, ok=True, nope=None)");
    bad += one("backslash", "write(path='a.txt', content='c:\\\\temp\\\\file')");
    bad += one("real-newline", "write(path='a.txt', content='line1\nline2')");
    bad += one("nested-list", "edit(path='x.py', lines=[1, 2, 3])");
    printf(bad ? "\n%d FAILURES\n" : "\nall pass\n", bad);
    return bad ? 1 : 0;
}
