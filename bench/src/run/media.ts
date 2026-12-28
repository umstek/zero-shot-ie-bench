import { createHash } from "node:crypto";
import { readFileSync, realpathSync, statSync } from "node:fs";
import { join, sep } from "node:path";
import type { SuiteItemOut } from "@zsib/schema";

/** Add a media item's bytes, refusing a file outside the suite's assets or one that is
 *  not the one that was reviewed. */
export function withMedia(input: SuiteItemOut["input"], dir: string): unknown {
  const media = input.media as { file: string; sha256: string } | undefined;
  if (!media) return input;
  const assets = realpathSync(join(dir, "assets"));
  const path = realpathSync(join(dir, media.file));
  if (!path.startsWith(assets + sep) || !statSync(path).isFile())
    throw new Error(`${media.file} is not a file in the suite's assets`);
  const bytes = readFileSync(path);
  if (createHash("sha256").update(bytes).digest("hex") !== media.sha256)
    throw new Error(`${media.file} changed since it was reviewed`);
  return { ...input, media: { ...media, data: bytes.toString("base64") } };
}
