import React from 'react';
import { StyleSheet, Text, View } from 'react-native';
import { Colors, Spacing, Typography } from '../theme/theme';
import { HazardDirection } from '../types/detection';
import { useAppSettings } from '../context/SettingsContext';

interface DirectionIndicatorProps {
  activeDirection: HazardDirection | null;
}

const REGIONS: HazardDirection[] = ['LEFT', 'CENTRE', 'RIGHT'];

export const DirectionIndicator: React.FC<DirectionIndicatorProps> = ({
  activeDirection,
}) => {
  const { fontScale } = useAppSettings();

  return (
    <View
      accessible
      accessibilityRole="text"
      accessibilityLabel={
        activeDirection
          ? `Obstacle direction: ${activeDirection}`
          : 'No active obstacle direction'
      }
      style={styles.container}
    >
      {REGIONS.map((dir) => {
        const isActive = activeDirection === dir;
        return (
          <View
            key={dir}
            style={[
              styles.cell,
              isActive ? styles.cellActive : styles.cellInactive,
            ]}
          >
            <Text
              style={[
                styles.label,
                {
                  color: isActive ? Colors.whiteButtonText : Colors.textMuted,
                  fontSize: Typography.body * fontScale,
                },
              ]}
            >
              {dir}
            </Text>
          </View>
        );
      })}
    </View>
  );
};

const styles = StyleSheet.create({
  container: {
    flexDirection: 'row',
    gap: Spacing.xs,
  },
  cell: {
    flex: 1,
    paddingVertical: 12,
    borderRadius: 10,
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 2,
  },
  cellActive: {
    backgroundColor: Colors.whiteButtonBg,
    borderColor: Colors.accentCyan,
  },
  cellInactive: {
    backgroundColor: Colors.surface,
    borderColor: Colors.surfaceBorder,
  },
  label: {
    fontWeight: '800',
    letterSpacing: 1,
  },
});

