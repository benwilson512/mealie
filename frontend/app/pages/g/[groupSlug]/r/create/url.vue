<template>
  <div>
    <v-form
      ref="domUrlForm"
      @submit.prevent="createByUrl(recipeUrl)"
    >
      <div>
        <v-card-title class="headline">
          {{ $t('recipe.scrape-recipe') }}
        </v-card-title>
        <v-card-text>
          <v-card-text class="pa-0">
            <p>{{ $t('recipe.scrape-recipe-description') }}</p>
            <p v-if="group?.aiProviderSettings?.audioProviderEnabled">
              {{ $t('recipe.scrape-recipe-description-transcription') }}
            </p>
          </v-card-text>
          <v-text-field
            v-model="recipeUrl"
            :label="$t('new-recipe.recipe-url')"
            :prepend-inner-icon="$globals.icons.link"
            validate-on="blur"
            autofocus
            variant="solo-filled"
            clearable
            class="rounded-lg mt-2"
            rounded
            :rules="[validators.url]"
            :hint="$t('new-recipe.url-form-hint')"
            persistent-hint
          />
        </v-card-text>
        <v-card-actions class="justify-center">
          <div style="width: 100%" class="text-center">
            <div style="width: 250px; margin: 0 auto">
              <BaseButton
                :disabled="recipeUrl === null"
                rounded
                block
                type="submit"
                :loading="state.loading"
              />
            </div>
            <v-card-text class="py-2">
              <!-- render &nbsp; to maintain layout -->
              {{ createStatus }}&nbsp;
            </v-card-text>
          </div>
        </v-card-actions>
      </div>
    </v-form>
    <v-expand-transition>
      <v-alert
        v-if="state.error"
        color="error"
        class="mt-6 white--text"
      >
        <v-card-title class="ma-0 pa-0">
          <v-icon
            start
            color="white"
            size="x-large"
          >
            {{ $globals.icons.robot }}
          </v-icon>
          {{ $t("new-recipe.error-title") }}
        </v-card-title>
        <v-divider class="my-3 mx-2" />

        <p>
          {{ $t("recipe.scrape-recipe-website-being-blocked") }}
        </p>
      </v-alert>
    </v-expand-transition>
  </div>
</template>

<script setup lang="ts">
import type { AxiosResponse } from "axios";
import { useUserApi } from "~/composables/api";
import { useGroupSelf } from "~/composables/use-groups";
import { useTagStore } from "~/composables/store/use-tag-store";
import { useNewRecipeOptions } from "~/composables/use-new-recipe-options";
import { findHttpUrl } from "~/composables/use-utils";
import { validators } from "~/composables/use-validators";
import type { VForm } from "~/types/auto-forms";

definePageMeta({
  key: route => route.path,
});
const state = reactive({
  error: false,
  loading: false,
});

const auth = useMealieAuth();
const api = useUserApi();
const route = useRoute();
const groupSlug = computed(() => route.params.groupSlug as string || auth.user.value?.groupSlug || "");
const { group } = useGroupSelf();

const router = useRouter();
const tags = useTagStore();

// Imports run on rails, so this page's options are fixed rather than offered. The page's own
// tags and categories are always requested: with AI enrichment on, the server swaps them for
// ones picked from the group's lists. The server parses the ingredients during the import, so
// the recipe opens without the parse dialog, and not in edit mode.
const IMPORT_TAGS = true;
const IMPORT_CATEGORIES = true;
const { navigateToRecipe } = useNewRecipeOptions({ enableStayInEditMode: false, enableParseRecipe: false });

function handleResponse(response: AxiosResponse<string> | null, refreshTags = false) {
  if (response?.status !== 201) {
    state.error = true;
    state.loading = false;
    return;
  }
  if (refreshTags) {
    tags.actions.refresh();
  }

  navigateToRecipe(response.data, groupSlug.value, `/g/${groupSlug.value}/r/create/url`);
}

const recipeUrl = computed({
  set(recipe_import_url: string | null) {
    if (recipe_import_url !== null) {
      recipe_import_url = recipe_import_url.trim();
      router.replace({ query: { ...route.query, recipe_import_url } });
    }
  },
  get() {
    // Prefer the 'url' share field (recipe_import_url, populated by Chrome when
    // sharing a page URL). Fall back to the 'text' share field (recipe_import_text)
    // for apps that share URLs as plain text. The text can also hold a title,
    // so use the first http/https URL in it.
    const urlFromField = route.query.recipe_import_url as string | null;
    if (urlFromField) {
      return urlFromField;
    }
    const textFromField = route.query.recipe_import_text as string | null;
    if (textFromField) {
      return findHttpUrl(textFromField);
    }
    return null;
  },
});

const domUrlForm = ref<VForm | null>(null);

// Remove import URL from query params when leaving the page
const isLeaving = ref(false);
onBeforeRouteLeave((to) => {
  if (isLeaving.value) {
    return;
  }
  isLeaving.value = true;
  router.replace({ query: undefined }).then(() => router.push(to));
});

const createStatus = ref<string | null>(null);
async function createByUrl(url: string | null) {
  if (url === null) {
    return;
  }

  if (!domUrlForm.value?.validate() || url === "") {
    console.log("Invalid URL", url);
    return;
  }
  state.loading = true;
  const { response } = await api.recipes.createOneByUrl(
    url,
    IMPORT_TAGS,
    IMPORT_CATEGORIES,
    (message: string) => createStatus.value = message,
  );
  createStatus.value = null;
  handleResponse(response, IMPORT_TAGS);
}
</script>
