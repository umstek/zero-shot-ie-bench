// Shared by the CLI, lake and both static apps. A build can outlive a
// provider's sunset date, so check it again when selecting a live route.
export function deploymentStatus(
  route: { status?: string; expires_on?: string },
  today = new Date().toISOString().slice(0, 10),
): string {
  if (route.expires_on && route.expires_on <= today) return "retired";
  return route.status ?? "active";
}

export function acceptsChoice(claims: {
  tracks: readonly string[];
  capabilities?: { custom_labels?: boolean };
}): boolean {
  return (
    claims.capabilities?.custom_labels !== false &&
    claims.tracks.some((t) => t === "decision" || t === "classify" || t === "rerank")
  );
}
