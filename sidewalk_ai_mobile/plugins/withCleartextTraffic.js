const { withAndroidManifest } = require('@expo/config-plugins');

/**
 * Enables cleartext LAN HTTP (http://<PC_LAN_IP>:5000) in AndroidManifest.xml
 * so physical Android builds can reach the local Flask development server.
 */
module.exports = function withCleartextTraffic(config) {
  return withAndroidManifest(config, (modConfig) => {
    const application = modConfig.modResults.manifest.application?.[0];
    if (application) {
      application.$['android:usesCleartextTraffic'] = 'true';
    }
    return modConfig;
  });
};
