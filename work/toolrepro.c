#include <stdio.h>
#include <string.h>
#include "toolparse.h"
#include "json.h"
int main(void) {
    const char *text = "<|tool_call_start|>[write(path='pancakes_recipe.txt', content='**Pancake Recipe**\\n\\n**Ingredients:**\\n- 1 cup all-purpose flour\\n- 1 tablespoon baking powder\\n- 1 teaspoon sugar\\n- 1/2 teaspoon salt\\n- 1 cup milk\\n- 1 egg\\n- 2 tablespoons melted butter (or oil)\\n\\n**Instructions:**\\n1. In a bowl, whisk together flour, baking powder, sugar, and salt.\\n2. In another bowl, beat the egg with milk and melted butter.\\n3. Pour the wet ingredients into the dry ingredients and stir until just combined.\\n4. Heat a non-stick skillet over medium heat and lightly grease with butter.\\n5. Pour 1/4 cup of batter onto the skillet for each pancake.\\n6. Cook until bubbles form on the surface and the edges look set, then flip.\\n7. Cook the other side until golden brown.\\n8. Serve hot with maple syrup or your favorite topping.\\n\\n*Tip: Don\\'t overmix the batter - lumps are fine for fluffy pancakes!*')]<|tool_call_end|>";
    const char *pos = text;
    tool_call_t tc;
    int r = parse_one_tool_call(text, &pos, &tc);
    printf("parse rc=%d name=%s\n", r, tc.name);
    printf("args (first 200): %.200s\n", tc.args);
    jval_t *j = json_parse(tc.args);
    printf("json_parse: %s\n", j ? "OK" : "FAIL");
    if (j) {
        const jval_t *c = json_obj_get(j, "content");
        if (c && c->type == J_STR) printf("content len=%zu first: %.60s\n", strlen(c->s), c->s);
        json_free(j);
    }
    return 0;
}
