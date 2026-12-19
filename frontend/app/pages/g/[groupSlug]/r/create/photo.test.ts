import { flushPromises, mount, type VueWrapper } from "@vue/test-utils";
import { ref } from "vue";
import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { createVuetify } from "vuetify";
import * as components from "vuetify/components";
import PhotoImportPage from "./photo.vue";

const mocks = vi.hoisted(() => ({
  createOneWithAI: vi.fn(),
  refreshTags: vi.fn(),
  replace: vi.fn(),
  push: vi.fn(),
  group: { value: null as unknown },
}));

vi.mock("~/composables/api", () => ({
  useUserApi: () => ({ recipes: { createOneWithAI: mocks.createOneWithAI } }),
}));
vi.mock("~/composables/use-groups", () => ({
  useGroupSelf: () => ({ group: mocks.group }),
}));
vi.mock("~/composables/store/use-tag-store", () => ({
  useTagStore: () => ({ actions: { refresh: mocks.refreshTags } }),
}));

const RecipeImportImagesStub = {
  name: "RecipeImportImages",
  props: ["modelValue", "documents", "hint", "disabled", "imagesEnabled"],
  emits: ["update:modelValue", "update:documents"],
  template: "<div class=\"recipe-import-images\" />",
};

describe("photo import page", () => {
  let wrapper: VueWrapper;

  function mountPage(imageProviderEnabled = true) {
    mocks.group = ref({ aiProviderSettings: { aiEnabled: true, imageProviderEnabled } });
    wrapper = mount(PhotoImportPage, {
      global: {
        plugins: [createVuetify({ components })],
        stubs: {
          RecipeImportImages: RecipeImportImagesStub,
          BaseButton: { template: "<button type=\"submit\" />" },
        },
        mocks: { $globals: { icons: { robot: "mdi-robot" } } },
      },
    });
  }

  async function choose(images: (Blob | File)[], documents: File[] = []) {
    const uploader = wrapper.findComponent(RecipeImportImagesStub);
    uploader.vm.$emit("update:modelValue", images);
    uploader.vm.$emit("update:documents", documents);
    await flushPromises();
  }

  async function submit() {
    await wrapper.get("form").trigger("submit");
    await flushPromises();
  }

  beforeEach(() => {
    vi.clearAllMocks();
    localStorage.clear();
    mocks.replace.mockResolvedValue(undefined);
    vi.stubGlobal("definePageMeta", vi.fn());
    vi.stubGlobal("useRoute", () => ({ params: { groupSlug: "home" }, path: "/g/home/r/create/photo" }));
    vi.stubGlobal("useRouter", () => ({ replace: mocks.replace, push: mocks.push }));
    vi.stubGlobal("useMealieAuth", () => ({ user: ref({ groupSlug: "home" }) }));
  });

  afterEach(() => {
    wrapper.unmount();
    vi.unstubAllGlobals();
  });

  test("sends only the photos and documents, with organizers created as a URL import does", async () => {
    mocks.createOneWithAI.mockResolvedValue({ data: "pancakes", error: null });
    mountPage();

    const photo = new File(["x"], "card.jpg", { type: "image/jpeg" });
    const document = new File(["x"], "recipe.pdf", { type: "application/pdf" });
    await choose([photo], [document]);
    await submit();

    expect(mocks.createOneWithAI).toHaveBeenCalledTimes(1);
    expect(mocks.createOneWithAI.mock.calls[0]![0]).toEqual({
      images: [photo],
      documents: [document],
      createNewOrganizers: true,
    });
    expect(mocks.refreshTags).toHaveBeenCalled();
  });

  test("opens the recipe without the parse dialog or edit mode, whatever the stored preferences", async () => {
    localStorage.setItem("recipe-create-preferences", JSON.stringify({ parseRecipe: true, stayInEditMode: true }));
    mocks.createOneWithAI.mockResolvedValue({ data: "pancakes", error: null });
    mountPage();

    await choose([new File(["x"], "card.jpg", { type: "image/jpeg" })]);
    await submit();

    expect(mocks.replace).toHaveBeenCalledWith("/g/home/r/create/photo");
    expect(mocks.push).toHaveBeenCalledWith("/g/home/r/pancakes");
  });

  test("does nothing until a photo or document is chosen", async () => {
    mountPage();

    await submit();

    expect(mocks.createOneWithAI).not.toHaveBeenCalled();
  });

  test("offers no text, URL or option fields", () => {
    mountPage();

    expect(wrapper.findAll("input:not([type=file]), textarea")).toHaveLength(0);
    expect(wrapper.findComponent(RecipeImportImagesStub).props("hint")).toBe(
      "Several photos are read together as one recipe.",
    );
  });

  test("shows the provider's error and stays on the page", async () => {
    mocks.createOneWithAI.mockResolvedValue({ data: null, error: { message: "No recipe found" } });
    mountPage();

    await choose([new File(["x"], "card.jpg", { type: "image/jpeg" })]);
    await submit();

    expect(wrapper.text()).toContain("No recipe found");
    expect(mocks.push).not.toHaveBeenCalled();
  });

  test("asks for an image provider when the group has none", () => {
    mountPage(false);

    expect(wrapper.text()).toContain("configure an image provider");
    expect(wrapper.findComponent(RecipeImportImagesStub).exists()).toBe(false);
  });
});
