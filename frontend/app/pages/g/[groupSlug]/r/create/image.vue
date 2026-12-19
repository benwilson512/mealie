<template>
  <div />
</template>

<script setup lang="ts">
const route = useRoute();
const router = useRouter();
const auth = useMealieAuth();

// The image importer was folded into the AI importer, which takes images alongside other content,
// and is offered as the photo importer. Kept as a redirect so existing links and bookmarks land there.
onMounted(() => {
  const groupSlug = route.params.groupSlug as string || auth.user.value?.groupSlug || "";
  router.replace(`/g/${groupSlug}/r/create/photo`);
});
</script>
