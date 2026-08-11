#include <stdio.h>
#include <string.h>
#include "tools.h"
int main(void) {
    tools_init_all();
    char buf[262144];
    tools_render_header(buf, sizeof(buf));
    printf("tools header: %zu bytes\n", strlen(buf));
    printf("first 300: %.300s\n", buf);
    return 0;
}
