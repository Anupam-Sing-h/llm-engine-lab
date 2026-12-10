import { loadCourse, validateBuiltChain } from './course.mjs';

const model = await loadCourse();
for (const warning of model.warnings ?? []) console.warn(`warning: ${warning}`);

const built = await validateBuiltChain(model);
if (built.errors.length) {
  console.error(built.errors.map((error) => `error: ${error}`).join('\n'));
  process.exitCode = 1;
} else {
  console.log(`Validated ${model.total} sub-lessons across ${model.modules.length} modules and the exact previous/next chain on ${built.checked} built pages.`);
}
