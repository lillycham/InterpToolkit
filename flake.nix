{
  description = "InterpToolkit: reusable SAE feature and neuron basis interpretability infrastructure";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    feature-sky = {
      url = "path:/Users/lcham/devel/feature-sky";
      flake = false;
    };
  };

  outputs = { self, nixpkgs, feature-sky }:
    let
      systems = [ "aarch64-darwin" "x86_64-darwin" "aarch64-linux" "x86_64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});

      # Build with any Python package set via `ps.callPackage interptoolkit.lib.package { }`,
      # or apply `overlays.default` to add `interptoolkit` to every Python package set.
      package = { buildPythonPackage, setuptools, torch, numpy, pytestCheckHook }:
        buildPythonPackage {
          pname = "interptoolkit";
          version = "0.1.0";
          pyproject = true;
          src = ./.;
          build-system = [ setuptools ];
          dependencies = [ torch numpy ];
          nativeCheckInputs = [ pytestCheckHook ];
          pythonImportsCheck = [ "interptoolkit" ];
          makeWrapperArgs = [
            "--set-default" "INTERPTOOLKIT_FEATURE_SKY_WEB" "${feature-sky}/web"
          ];
        };
    in {
      lib.package = package;

      overlays.default = final: prev: {
        pythonPackagesExtensions = prev.pythonPackagesExtensions ++ [
          (pyfinal: pyprev: { interptoolkit = pyfinal.callPackage package { }; })
        ];
      };

      packages = forAllSystems (pkgs: {
        default = pkgs.python3Packages.callPackage package { };
      });

      devShells = forAllSystems (pkgs:
        let
          pythonEnv = pkgs.python3.withPackages (ps: with ps; [
            torch
            numpy
            umap-learn
            transformers
            safetensors
            huggingface-hub
            tokenizers
            pytest
          ]);
        in {
          default = pkgs.mkShell {
            packages = [ pythonEnv ];
            shellHook = ''
              # Stable symlink for editors, since store paths change on updates.
              ln -sfn "${pythonEnv}" .python-env
              export PYTHONPATH="$PWD''${PYTHONPATH:+:$PYTHONPATH}"
              export INTERPTOOLKIT_FEATURE_SKY_WEB="''${INTERPTOOLKIT_FEATURE_SKY_WEB:-${feature-sky}/web}"
            '';
          };
        });
    };
}
