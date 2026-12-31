import unittest

from mapping_contract import (
    MappingDescriptor,
    MappingProperties,
    MappingRegistry,
    validate_mapping_descriptor,
)


class MappingContractTests(unittest.TestCase):
    def setUp(self):
        self.registry = MappingRegistry()
        self.identity = MappingDescriptor(
            mapping_id="matrixflow.test.identity-bytes",
            source_domain="opaque-byte-sequence",
            destination_domain="opaque-byte-sequence",
            version="1.0",
            properties=MappingProperties(
                bijective=True, injective=True, surjective=True,
                lossy=False, inverse_available=True,
            ),
        )
        self.registry.register(self.identity, lambda value: value, lambda value: value)

    def test_identity_mapping_is_exhaustively_reversible_for_single_bytes(self):
        for value in range(256):
            source = bytes((value,))
            mapped = self.registry.map(self.identity.mapping_id, source)
            self.assertEqual(mapped, source)
            self.assertEqual(self.registry.invert(self.identity.mapping_id, mapped), source)

    def test_identity_mapping_round_trips_arbitrary_buffers(self):
        fixtures = (b"", b"MatrixFlow", bytes(range(256)), b"\\x00\\xff" * 1024)
        for source in fixtures:
            with self.subTest(length=len(source)):
                self.assertEqual(
                    self.registry.invert(
                        self.identity.mapping_id,
                        self.registry.map(self.identity.mapping_id, source),
                    ),
                    source,
                )

    def test_explicit_lossy_projection_is_not_reversible(self):
        descriptor = MappingDescriptor(
            mapping_id="matrixflow.test.first-byte-projection",
            source_domain="nonempty-byte-sequence",
            destination_domain="single-byte",
            version="1.0",
            properties=MappingProperties(
                bijective=False, injective=False, surjective=True,
                lossy=True, inverse_available=False,
            ),
        )

        def first_byte(payload):
            if not payload:
                raise ValueError("source sequence must be nonempty")
            return payload[:1]

        self.registry.register(descriptor, first_byte)
        self.assertEqual(self.registry.map(descriptor.mapping_id, b"abc"), b"a")
        self.assertEqual(self.registry.map(descriptor.mapping_id, b"axy"), b"a")
        with self.assertRaisesRegex(ValueError, "no inverse"):
            self.registry.invert(descriptor.mapping_id, b"a")

    def test_property_contradictions_are_rejected(self):
        invalid = MappingDescriptor(
            mapping_id="invalid",
            source_domain="A",
            destination_domain="B",
            version="1",
            properties=MappingProperties(
                bijective=True, injective=True, surjective=False,
                lossy=False, inverse_available=True,
            ),
        )
        with self.assertRaisesRegex(ValueError, "bijective"):
            validate_mapping_descriptor(invalid)

        invalid_loss = MappingDescriptor(
            mapping_id="invalid-loss",
            source_domain="A",
            destination_domain="B",
            version="1",
            properties=MappingProperties(
                bijective=False, injective=True, surjective=False,
                lossy=True, inverse_available=False,
            ),
        )
        with self.assertRaisesRegex(ValueError, "non-injectivity"):
            validate_mapping_descriptor(invalid_loss)

    def test_inverse_claim_requires_inverse_implementation(self):
        with self.assertRaisesRegex(ValueError, "requires an executable inverse"):
            self.registry.register(
                MappingDescriptor(
                    mapping_id="missing-inverse",
                    source_domain="A",
                    destination_domain="B",
                    version="1",
                    properties=MappingProperties(
                        bijective=True, injective=True, surjective=True,
                        lossy=False, inverse_available=True,
                    ),
                ),
                lambda value: value,
            )

    def test_duplicate_and_unknown_mappings_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "already registered"):
            self.registry.register(self.identity, lambda value: value, lambda value: value)
        with self.assertRaisesRegex(KeyError, "unknown mapping"):
            self.registry.map("missing", b"x")

    def test_mapping_functions_must_preserve_byte_payload_contract(self):
        self.registry.register(
            MappingDescriptor(
                mapping_id="bad-return",
                source_domain="A",
                destination_domain="B",
                version="1",
                properties=MappingProperties(
                    bijective=False, injective=False, surjective=False,
                    lossy=True, inverse_available=False,
                ),
            ),
            lambda value: "not bytes",
        )
        with self.assertRaisesRegex(TypeError, "must return bytes"):
            self.registry.map("bad-return", b"x")


if __name__ == "__main__":
    unittest.main()
