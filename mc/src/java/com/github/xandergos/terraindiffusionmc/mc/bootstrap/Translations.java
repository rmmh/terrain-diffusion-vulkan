package com.github.xandergos.terraindiffusionmc.mc.bootstrap;

import com.google.gson.JsonElement;
import com.google.gson.JsonParser;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.util.Map;

/**
 * The mod's translations from its own jar (shared code, no Minecraft types): each release's ClientLanguageMixin only
 * hands over the language and the map being filled.
 */
public final class Translations {
  private Translations() {
  }

  /** Adds the mod's strings for {@code language} (e.g. "en_us") to {@code out}, keeping entries already there. */
  public static void addTo(String language, Map<String, String> out) {
    String path = "assets/terrain-diffusion-mc/lang/" + language + ".json";
    try (InputStream in = Translations.class.getClassLoader().getResourceAsStream(path)) {
      if (in == null) return;
      // Not JsonParser.parseReader: Minecraft 1.17.1 ships gson 2.8.0 (this class compiles for every release).
      for (Map.Entry<String, JsonElement> e : new JsonParser().parse(
          new InputStreamReader(in, StandardCharsets.UTF_8)).getAsJsonObject().entrySet()) {
        out.putIfAbsent(e.getKey(), e.getValue().getAsString());
      }
    } catch (IOException | RuntimeException ignored) {
      // Untranslated keys are shown instead.
    }
  }
}
