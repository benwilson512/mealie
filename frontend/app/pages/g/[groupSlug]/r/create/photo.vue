<template>
  <v-form @submit.prevent="createRecipe">
    <div>
      <v-card-title class="headline">
        {{ $t('recipe.import-from-photo') }}
      </v-card-title>
      <v-card-text v-if="group && !imagesEnabled">
        <v-alert type="info" variant="tonal">
          {{ $t('recipe.import-with-ai-image-provider-required') }}
        </v-alert>
      </v-card-text>
      <template v-else-if="imagesEnabled">
        <v-card-text>
          <p>{{ $t('recipe.import-from-photo-description') }}</p>
          <div class="mt-6">
            <RecipeImportImages
              v-model="uploadedImages"
              v-model:documents="documentFiles"
              :hint="$t('recipe.import-from-photo-upload-files-hint')"
              :disabled="state.loading"
            />
          </div>
        </v-card-text>
        <v-card-actions class="justify-center">
          <div style="width: 100%" class="text-center">
            <div style="width: 250px; margin: 0 auto">
              <BaseButton
                :disabled="!hasSource"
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
      </template>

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

          <p>{{ state.errorMessage || $t("recipe.import-with-ai-error-details") }}</p>
        </v-alert>
      </v-expand-transition>
    </div>
  </v-form>
</template>

<script setup lang="ts">
import { useUserApi } from "~/composables/api";
import { useGroupSelf } from "~/composables/use-groups";
import { useTagStore } from "~/composables/store/use-tag-store";
import { useNewRecipeOptions } from "~/composables/use-new-recipe-options";

definePageMeta({
  key: route => route.path,
});

const state = reactive({
  error: false,
  errorMessage: "",
  loading: false,
});

const api = useUserApi();
const auth = useMealieAuth();
const route = useRoute();
const tags = useTagStore();
const { group } = useGroupSelf();

const groupSlug = computed(() => route.params.groupSlug as string || auth.user.value?.groupSlug || "");
const imagesEnabled = computed(() => !!group.value?.aiProviderSettings?.imageProviderEnabled);

const uploadedImages = ref<(Blob | File)[]>([]);
const documentFiles = ref<File[]>([]);
const createStatus = ref<string | null>(null);

const hasSource = computed(() => !!(uploadedImages.value.length || documentFiles.value.length));

// Imports run on rails, so this page's options are fixed rather than offered, as on the URL page.
// The provider picks the recipe's tags and categories, preferring the group's own, and any it
// names that don't exist yet are created, as a URL import creates the ones it's given. The server
// parses the ingredients during the import, so the recipe opens without the parse dialog, and not
// in edit mode. The first photo becomes the cover image.
const CREATE_NEW_ORGANIZERS = true;
const { navigateToRecipe } = useNewRecipeOptions({ enableStayInEditMode: false, enableParseRecipe: false });

async function createRecipe() {
  if (!hasSource.value || state.loading) {
    return;
  }

  state.error = false;
  state.errorMessage = "";
  state.loading = true;

  const { data, error } = await api.recipes.createOneWithAI(
    {
      images: uploadedImages.value,
      documents: documentFiles.value,
      createNewOrganizers: CREATE_NEW_ORGANIZERS,
    },
    (message: string) => createStatus.value = message,
  );

  createStatus.value = null;

  if (error || !data) {
    state.error = true;
    state.errorMessage = error?.message || "";
    state.loading = false;
    return;
  }

  tags.actions.refresh();
  navigateToRecipe(data, groupSlug.value, `/g/${groupSlug.value}/r/create/photo`);
}
</script>
